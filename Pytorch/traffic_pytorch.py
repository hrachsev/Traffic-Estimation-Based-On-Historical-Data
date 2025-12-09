import os
import glob
import osmnx as ox
import networkx as nx
import pandas as pd
import numpy as np
import holidays
import joblib
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import LabelEncoder, StandardScaler
import folium
import webbrowser
from shapely.geometry import LineString
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


LONDON_GRAPH_FILE = "london_graph.graphml"
YEREVAN_GRAPH_FILE = "yerevan_graph.graphml"
MODEL_FILE = "traffic_nn_model.pt"
ENC_FILE = "traffic_nn_encoders.joblib"
MERGED_FILE = "merged_traffic_edges.pkl"
PARQUET_FOLDER = r"C:\Users\USER\Desktop\speed_classes\london"  # Please write the path of the folder which contains the dataset (Parquet files)
HOLIDAY_COUNTRY = "AM"
LONDON_CENTER = (51.5074, -0.1278)
YEREVAN_CENTER = (40.1792, 44.4991)
RANDOM_SEED = 42
BATCH_SIZE = 32

def download_or_load_graph(place_name, graph_file):
    if os.path.exists(graph_file):
        print(f"Loading saved graph for {place_name}...")
        G = ox.load_graphml(graph_file)
    else:
        print(f"Downloading OSM graph for {place_name}...")
        G = ox.graph_from_place(place_name, network_type="drive")
        G = ox.distance.add_edge_lengths(G)
        for u,v,k,d in G.edges(keys=True, data=True):
            if 'maxspeed' not in d:
                d['maxspeed'] = 50
        ox.save_graphml(G, graph_file)
        print(f"Graph saved: {graph_file}")
    return G

def get_edges_dataframe(G):
    print("Converting graph to edge dataframe...")
    edges = ox.graph_to_gdfs(G, nodes=False).reset_index()
    edges['edge_key'] = edges['u'].astype(str) + "_" + edges['v'].astype(str)
    for col in ['lanes','maxspeed','highway']:
        edges[col] = edges[col].apply(lambda x: x[0] if isinstance(x,list) else x)
    def parse_maxspeed(x):
        if pd.isna(x): return np.nan
        if isinstance(x,str):
            x = x.lower().replace("mph","").replace("kph","").strip()
        try: return float(x)
        except: return np.nan
    edges['maxspeed'] = edges['maxspeed'].apply(parse_maxspeed)
    edges['lanes'] = pd.to_numeric(edges['lanes'], errors='coerce')
    edges['length'] = pd.to_numeric(edges['length'], errors='coerce')
    edges = edges.rename(columns={'length':'length_m'})
    print(f"Edges prepared: {len(edges)}")
    return edges[['edge_key','u','v','length_m','highway','lanes','maxspeed']]

def load_parquet_files(folder, max_files):
    print(f"Loading up to {max_files} files from: {folder}")
    all_files = glob.glob(os.path.join(folder,"*.parquet"))[:max_files]
    if not all_files:
        raise ValueError("No parquet files loaded!")
    dfs = []
    for f in all_files:
        try:
            df = pd.read_parquet(f)
            dfs.append(df)
        except Exception as e:
            print(f"Skipping {f}, error: {e}")
    full_df = pd.concat(dfs, ignore_index=True)
    print(f"Rows loaded: {len(full_df)}")
    return full_df

def prepare_training_df(parquet_df, edges_gdf):
    if os.path.exists(MERGED_FILE):
        answer = input("Cached merged dataframe exists. Reuse it? (y/n): ")
        if answer.lower().startswith("y"):
            merged = pd.read_pickle(MERGED_FILE)
            return merged
    print("Merging traffic data with OSM edges...")
    parquet_df = parquet_df.copy()
    parquet_df['edge_key'] = parquet_df['u'].astype(str) + "_" + parquet_df['v'].astype(str)
    edges_gdf = edges_gdf.drop_duplicates(subset=['edge_key'])
    merged = parquet_df.merge(edges_gdf, on='edge_key', how='left', suffixes=("","_osm"))
    merged.to_pickle(MERGED_FILE)
    print(f"Merged dataframe saved, size: {len(merged)}")
    return merged

def preprocess_for_nn(df):
    print("Preprocessing features for neural network...")
    df['lanes'] = pd.to_numeric(df['lanes'], errors='coerce').fillna(1)
    df['maxspeed'] = pd.to_numeric(df['maxspeed'], errors='coerce').fillna(50)
    df['length_m'] = pd.to_numeric(df['length_m'], errors='coerce').fillna(df['length_m'].median())
    df['day'] = pd.to_datetime(df['day'])
    df['hour'] = df['t']//1
    df['weekday'] = df['day'].dt.weekday
    country_hols = holidays.CountryHoliday(HOLIDAY_COUNTRY)
    df['is_holiday'] = df['day'].dt.date.apply(lambda d: 1 if d in country_hols else 0)
    df['highway'] = df['highway'].fillna('unknown')
    le_highway = LabelEncoder()
    df['highway_enc'] = le_highway.fit_transform(df['highway'].astype(str))

    features = ['length_m','lanes','maxspeed','hour','weekday','is_holiday','highway_enc']
    X = df[features].astype(float).values
    y = df['median_speed_kph'].astype(float).values

    mask = np.all(np.isfinite(X), axis=1) & np.isfinite(y)
    X = X[mask]
    y = y[mask]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print("Preprocessing complete")
    encs = {'le_highway': le_highway, 'scaler': scaler}
    return X_scaled, y, encs, features

class TrafficNN(nn.Module):
    def __init__(self, input_dim):
        super(TrafficNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim,128),
            nn.ReLU(),
            nn.Linear(128,64),
            nn.ReLU(),
            nn.Linear(64,1)
        )
    def forward(self,x):
        return self.net(x)

def train_nn(X, y):
    print("Training neural network (PyTorch)...")
    device = "cuda" if torch.cuda.is_available() else "cpu"


    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED
    )


    X_train_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).view(-1, 1).to(device)

    X_val_t = torch.tensor(X_val, dtype=torch.float32).to(device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32).view(-1, 1).to(device)


    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t),
                              batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val_t, y_val_t),
                            batch_size=BATCH_SIZE, shuffle=False)


    model = TrafficNN(X.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    epochs = 20

    train_losses = []
    val_losses = []


    for epoch in range(epochs):
        model.train()
        epoch_train_loss = 0.0

        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item()


        model.eval()
        epoch_val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                pred = model(xb)
                epoch_val_loss += criterion(pred, yb).item()

        train_losses.append(epoch_train_loss / len(train_loader))
        val_losses.append(epoch_val_loss / len(val_loader))

        print(f"Epoch {epoch+1}/{epochs} | "
              f"Train Loss: {train_losses[-1]:.4f} | "
              f"Val Loss: {val_losses[-1]:.4f}")


    model.eval()
    with torch.no_grad():
        val_pred = model(X_val_t).cpu().numpy().flatten()

    y_val_arr = np.array(y_val).flatten()

    mse = mean_squared_error(y_val_arr, val_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_val_arr, val_pred)
    r2 = r2_score(y_val_arr, val_pred)

    print("\n===== VALIDATION METRICS =====")
    print(f"MAE:  {mae:.3f}")
    print(f"RMSE: {rmse:.3f}")
    print(f"R²:   {r2:.3f}")
    print("==============================")


    metrics = {"mae": mae, "rmse": rmse, "r2": r2}
    joblib.dump(metrics, "nn_val_metrics.joblib")

    plt.figure(figsize=(8,5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Neural Network Training Curve")
    plt.legend()
    plt.grid(True)
    plt.savefig("nn_training_curve.png", dpi=150)
    plt.close()

    print("Training curve saved to nn_training_curve.png")

    return model


def pick_points_on_map(center):
    m = folium.Map(location=center, zoom_start=14)
    folium.LatLngPopup().add_to(m)
    tmp_path = os.path.abspath("map_click.html")
    m.save(tmp_path)
    webbrowser.open('file://' + tmp_path)
    print("\nClick START and END on the map, then enter coordinates below:")
    lat1=float(input("Start lat: "))
    lon1=float(input("Start lon: "))
    lat2=float(input("End lat: "))
    lon2=float(input("End lon: "))
    return (lat1,lon1),(lat2,lon2)

def predict_and_draw(G, model, encs, start_point, end_point, dt):
    s_lat, s_lng = start_point
    e_lat, e_lng = end_point

    orig_node = ox.distance.nearest_nodes(G, X=s_lng, Y=s_lat)
    dest_node = ox.distance.nearest_nodes(G, X=e_lng, Y=e_lat)

    try:
        route = nx.shortest_path(G, orig_node, dest_node, weight="length")
    except nx.NetworkXNoPath:
        print("No path found between points")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.eval()

    m = folium.Map(location=YEREVAN_CENTER, zoom_start=14)
    folium.Marker(location=start_point, popup="START", icon=folium.Icon(color="green")).add_to(m)
    folium.Marker(location=end_point, popup="END", icon=folium.Icon(color="red")).add_to(m)

    for i in range(len(route)-1):
        u, v = route[i], route[i+1]
        data = G.get_edge_data(u, v)

        edge = data[list(data.keys())[0]] if isinstance(data, dict) else data

        length_m = edge.get('length', 100)
        try: length_m = float(length_m)
        except: length_m = 100

        lanes = edge.get('lanes', 1)
        if isinstance(lanes, list):
            lanes = lanes[0]
        try: lanes = float(lanes)
        except: lanes = 1


        maxspeed = edge.get('maxspeed', 60)
        if isinstance(maxspeed, list):
            maxspeed = maxspeed[0]

        try:
            maxspeed = str(maxspeed).lower().replace("mph", "").replace("kph", "")
            maxspeed = float(maxspeed)
        except:
            maxspeed = 60

        highway = edge.get("highway", "unknown")
        if isinstance(highway, list):
            highway = highway[0]

        try:
            highway_enc = encs['le_highway'].transform([str(highway)])[0]
        except:
            highway_enc = 0


        hour = dt.hour
        weekday = dt.weekday()
        is_hol = 1 if dt.date() in holidays.CountryHoliday(HOLIDAY_COUNTRY) else 0


        features = np.array(
            [[length_m, lanes, maxspeed, hour, weekday, is_hol, highway_enc]],
            dtype=np.float32
        )


        features = encs['scaler'].transform(features)


        with torch.no_grad():
            pred_speed = model(torch.tensor(features).to(device)).cpu().item()


        if pred_speed < 20: color="red"
        elif pred_speed < 40: color="orange"
        elif pred_speed < 60: color="yellow"
        else: color="green"


        geom = edge.get(
            "geometry",
            LineString([(G.nodes[u]["x"], G.nodes[u]["y"]), (G.nodes[v]["x"], G.nodes[v]["y"])])
        )

        points = [geom.interpolate(j/5, normalized=True) for j in range(6)]
        for j in range(len(points)-1):
            p1, p2 = points[j], points[j+1]
            folium.PolyLine([(p1.y, p1.x), (p2.y, p2.x)],
                            color=color, weight=6, opacity=0.8).add_to(m)

    tmp_path = os.path.abspath("route_map.html")
    m.save(tmp_path)
    webbrowser.open('file://' + tmp_path)


if __name__=="__main__":
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)


    G_london = download_or_load_graph("London, UK", LONDON_GRAPH_FILE)
    edges_gdf = get_edges_dataframe(G_london)
    num_files = int(input("Enter number of parquet files to load for training (1-110): "))
    parquet_df = load_parquet_files(PARQUET_FOLDER, max_files=num_files)
    merged_df = prepare_training_df(parquet_df, edges_gdf)
    X, y, encs, features = preprocess_for_nn(merged_df)

    if os.path.exists(MODEL_FILE):
        ans = input("Saved model exists. Retrain? (y/n): ")
        if ans.lower().startswith("y"):
            model = train_nn(X,y)
        else:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = TrafficNN(X.shape[1]).to(device)
            model.load_state_dict(torch.load(MODEL_FILE,map_location=device))
    else:
        model = train_nn(X,y)

    torch.save(model.state_dict(), MODEL_FILE)
    joblib.dump(encs, ENC_FILE)
    print("Model and encoders saved")


    G_yerevan = download_or_load_graph("Yerevan, Armenia", YEREVAN_GRAPH_FILE)
    start_point, end_point = pick_points_on_map(YEREVAN_CENTER)
    dt_str = input("Enter date and hour (YYYY-MM-DD HH:MM): ")
    dt = pd.to_datetime(dt_str)
    predict_and_draw(G_yerevan, model, encs, start_point, end_point, dt)
