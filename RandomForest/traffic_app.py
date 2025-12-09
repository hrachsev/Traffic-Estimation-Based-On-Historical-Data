import os
import osmnx as ox
import networkx as nx
import folium
import webbrowser
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import holidays
import joblib
from shapely.geometry import LineString
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


GRAPH_FILE = "yerevan_graph.graphml"
MODEL_FILE = "traffic_model.joblib"
ENC_FILE = "traffic_encoders.joblib"
N_PAIRS = 2000
SAMPLES_PER_PAIR = 300
RANDOM_SEED = 42
CENTER = (40.179186, 44.499103)

def download_or_load_graph():
    if os.path.exists(GRAPH_FILE):
        G = ox.load_graphml(GRAPH_FILE)
        print("Loaded saved graph")
    else:
        print("Downloading Yerevan graph...")
        G = ox.graph_from_place("Yerevan, Armenia", network_type="drive")
        G = ox.distance.add_edge_lengths(G)
        G = ox.speed.add_edge_speeds(G)
        G = ox.speed.add_edge_travel_times(G)
        ox.save_graphml(G, GRAPH_FILE)
        print("Saved graph to", GRAPH_FILE)
    return G

def armenian_holidays_between(start_date, end_date):
    hols = holidays.CountryHoliday('AM')
    dates = set()
    cur = start_date
    while cur <= end_date:
        if cur in hols:
            dates.add(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)
    return dates

def generate_synthetic_dataset(G, intersections_list, n_pairs=N_PAIRS, samples_per_pair=SAMPLES_PER_PAIR, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    node_ids = [n for n in intersections_list]
    pairs = rng.choice(node_ids, size=(n_pairs,2), replace=False)
    end_date = datetime.now().date()
    start_date = end_date - timedelta(days=365*2)
    total_days = (end_date - start_date).days + 1
    armenian_hols = armenian_holidays_between(start_date, end_date)
    rows=[]
    weather_types = ["clear","cloudy","rain","snow"]
    for idx in range(n_pairs):
        s,e=int(pairs[idx,0]), int(pairs[idx,1])
        try:
            route = nx.shortest_path(G,s,e,weight="length")
            length_m = nx.path_weight(G, route, weight="length")
            distance_km = max(0.1,length_m/1000.0)
        except:
            distance_km = float(np.clip(rng.normal(3.0,2.0),0.5,20.0))
        base_flow = max(20,int(200+rng.normal(0,150)+distance_km*10))
        for _ in range(samples_per_pair):
            offset_days = int(rng.integers(0,total_days))
            dt_date = start_date + timedelta(days=offset_days)
            hour = int(rng.integers(0,24))
            weekday = dt_date.weekday()
            month = dt_date.month
            date_str = dt_date.strftime("%Y-%m-%d")
            is_hol = 1 if date_str in armenian_hols else 0
            weather = rng.choice(weather_types, p=[0.6,0.2,0.15,0.05])
            rush=1.0
            if 7<=hour<=9: rush+=rng.normal(0.9,0.25)
            if 17<=hour<=19: rush+=rng.normal(1.0,0.3)
            if weekday>=5: rush*=0.8
            if is_hol: rush*=rng.choice([0.6,1.3],p=[0.8,0.2])
            weather_mul = {"clear":1.0,"cloudy":0.95,"rain":1.2,"snow":1.5}[weather]
            dist_effect = 1.0 + (distance_km/10.0)
            flow = max(1.0, base_flow*rush*weather_mul*dist_effect+rng.normal(0,10))
            travel_time = max(1.0,(distance_km/max(0.5,(flow/200.0)))*60.0+rng.normal(0,2))
            rows.append({
                "start": s,"end": e,"hour": hour,"weekday":weekday,"month":month,
                "is_holiday": is_hol,"weather":weather,"distance_km":float(distance_km),
                "flow":float(flow),"travel_time_min":float(travel_time)
            })
    df = pd.DataFrame(rows)
    return df

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

def train_and_save_model(df):
    le_start = LabelEncoder()
    le_end = LabelEncoder()
    le_weather = LabelEncoder()

    df["start_enc"] = le_start.fit_transform(df["start"])
    df["end_enc"] = le_end.fit_transform(df["end"])
    df["weather_enc"] = le_weather.fit_transform(df["weather"])

    features = ["start_enc","end_enc","hour","weekday","month",
                "is_holiday","weather_enc","distance_km"]
    X = df[features].values
    y = df["flow"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED
    )

    print("\nTraining RandomForestRegressor on synthetic data...")
    model = RandomForestRegressor(
        n_estimators=150,
        n_jobs=-1,
        random_state=RANDOM_SEED
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print("\n===== MODEL EVALUATION (TEST SET) =====")
    print(f"MAE  (Mean Absolute Error):      {mae:.3f}")
    print(f"RMSE (Root Mean Squared Error):  {rmse:.3f}")
    print(f"R²   (Coefficient of Determination): {r2:.3f}")
    print("========================================\n")

    joblib.dump(model, MODEL_FILE)
    joblib.dump({
        "le_start": le_start,
        "le_end": le_end,
        "le_weather": le_weather
    }, ENC_FILE)

    print("Model trained, evaluated, and saved successfully.")
    return model, {
        "le_start": le_start,
        "le_end": le_end,
        "le_weather": le_weather
    }

def pick_points_on_map(G):
    center = CENTER
    m = folium.Map(location=center, zoom_start=14)
    folium.TileLayer("cartodb positron").add_to(m)
    folium.LatLngPopup().add_to(m)
    tmp_path = os.path.abspath("yerevan_map_click.html")
    m.save(tmp_path)
    webbrowser.open('file://' + tmp_path)
    print("\nClick START and END on the map, then enter coordinates below:")
    lat1=float(input("Start lat: "))
    lon1=float(input("Start lon: "))
    lat2=float(input("End lat: "))
    lon2=float(input("End lon: "))
    return (lat1, lon1),(lat2, lon2)

def flow_to_color(flow, max_flow):
    min_flow = 50.0
    ratio = (flow - min_flow)/(max_flow - min_flow) if max_flow>min_flow else 0.5
    ratio = max(0.0, min(1.0, ratio))
    if ratio < 0.5:
        r = int(255*(ratio*2))
        g = 255
    else:
        r = 255
        g = int(255*(1-(ratio-0.5)*2))
    b = 0
    return '#{:02x}{:02x}{:02x}'.format(r,g,b)

def predict_and_draw(G, model, encs, start_point, end_point, dt, weather):
    s_lat, s_lng = start_point
    e_lat, e_lng = end_point
    orig_node = ox.distance.nearest_nodes(G, X=s_lng, Y=s_lat)
    dest_node = ox.distance.nearest_nodes(G, X=e_lng, Y=e_lat)

    route = nx.shortest_path(G, orig_node, dest_node, weight="travel_time")
    route_len_m = nx.path_weight(G, route, weight="length")
    route_len_km = route_len_m / 1000.0

    hour, weekday, month = dt.hour, dt.weekday(), dt.month
    date_str = dt.date().strftime("%Y-%m-%d")
    is_hol = 1 if date_str in armenian_holidays_between(dt.date(), dt.date()) else 0
    le_start = encs["le_start"]
    le_end = encs["le_end"]
    le_weather = encs["le_weather"]

    start_enc = le_start.transform([orig_node])[0] if orig_node in le_start.classes_ else 0
    end_enc = le_end.transform([dest_node])[0] if dest_node in le_end.classes_ else 0
    weather_enc = le_weather.transform([weather])[0] if weather in le_weather.classes_ else 0

    X = np.array([[start_enc, end_enc, hour, weekday, month, is_hol, weather_enc, route_len_km]])
    pred_flow = float(model.predict(X)[0])
    est_travel_time = max(1.0,(route_len_km/max(0.01,(pred_flow/200.0)))*60.0)
    print(f"\nPredicted flow: {pred_flow:.1f} veh/hr  | Estimated travel time: {est_travel_time:.1f} min")


    m = folium.Map(location=CENTER, zoom_start=14)
    folium.Marker(location=start_point, popup="START", icon=folium.Icon(color="green")).add_to(m)
    folium.Marker(location=end_point, popup="END", icon=folium.Icon(color="red")).add_to(m)

    for i in range(len(route)-1):
        u,v = route[i], route[i+1]
        data = G.get_edge_data(u,v)
        edge = data[list(data.keys())[0]] if isinstance(data, dict) else data
        geom = edge["geometry"] if "geometry" in edge else LineString([(G.nodes[u]["x"], G.nodes[u]["y"]),
                                                                     (G.nodes[v]["x"], G.nodes[v]["y"])])
        num_points = max(int(geom.length*5),2)
        points = [geom.interpolate(float(j)/num_points, normalized=True) for j in range(num_points+1)]
        for j in range(len(points)-1):
            p1 = points[j]; p2 = points[j+1]
            intensity = pred_flow*np.random.uniform(0.8,1.2)
            color = flow_to_color(intensity,pred_flow)
            folium.PolyLine([(p1.y,p1.x),(p2.y,p2.x)],color=color,weight=6,opacity=0.8).add_to(m)

    tmp_path = os.path.abspath("yerevan_route_map_highres.html")
    m.save(tmp_path)
    webbrowser.open('file://' + tmp_path)

if __name__ == "__main__":
    G = download_or_load_graph()
    intersections = [n for n, d in G.degree() if d >= 2]

    use_saved = 'n'
    if os.path.exists(MODEL_FILE) and os.path.exists(ENC_FILE):
        use_saved = input("Saved model detected. Use saved model? (y/n): ").strip().lower()

    if use_saved == 'y':
        try:
            model = joblib.load(MODEL_FILE)
            encs = joblib.load(ENC_FILE)
            print("Loaded saved model.")
        except:
            print("Failed to load saved model; retraining instead.")
            df = generate_synthetic_dataset(G, intersections)
            model, encs = train_and_save_model(df)

    else:
        print("Regenerating synthetic dataset and training a new model...")
        df = generate_synthetic_dataset(G, intersections)
        model, encs = train_and_save_model(df)

    start_point, end_point = pick_points_on_map(G)

    dt_str = input("Enter date and hour (YYYY-MM-DD HH:MM): ")
    dt = datetime.strptime(dt_str, "%Y-%m-%d %H:%M")
    weather = input("Enter weather [clear/cloudy/rain/snow]: ")

    predict_and_draw(G, model, encs, start_point, end_point, dt, weather)
