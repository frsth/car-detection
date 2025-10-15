from data.fetcher import ImageFetcher
from model.inference import CarCounter
import json
from datetime import datetime 
import pandas as pd
import os
import matplotlib.pyplot as plt
from apscheduler.schedulers.background import BackgroundScheduler
import seaborn as sns
import time

model_path = 'model/yolov8m.pt'
with open("config/polygons.json") as f:
    camera_data = json.load(f)

data_file  = "data/car_counts.csv"
sns.set_theme()

def CountCars(camera_data: list) -> list:

    cam_count_data = []

    for cam in camera_data:
        cam_name = cam['name']
        cam_url = cam['url']
        cam_polygon = cam['roi_polygon']
        timestamp = datetime.now()
        # Fetch img
        fetcher = ImageFetcher()
        img = fetcher.from_url(cam_url)

        # Count cars
        counter = CarCounter(model_path=model_path, polygon=cam_polygon)
        num_cars = counter.predict(img)
        cam_count_data.append({'cam_name':cam_name, 'timestamp':timestamp, 'num_cars': num_cars})

    return cam_count_data


def save_data(results: list, csv_path:str) -> None:

    df = pd.DataFrame(results)
    if os.path.isfile(csv_path):
        df_old = pd.read_csv(csv_path)

        df_new = pd.concat([df_old,df])
    else:
        df_new = df
    df_new  = df_new.drop_duplicates()
    df_new.to_csv(csv_path, index = False)


def update_plot(csv_path:str):
    """Read the log and plot car counts."""
    df = pd.read_csv(csv_path)
    df["timestamp"] = df["timestamp"].str.slice(0,16)
    plt.clf()
    for cam_name, group in df.groupby("cam_name"):
        plt.plot(group["timestamp"], group["num_cars"], label=cam_name, marker = '.')
    plt.legend()
    plt.xlabel("Time")
    plt.ylabel("Number of Cars")
    plt.title("Traffic over Time")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("data/car_counts_plot.png")
    # plt.show()

def job():
    cam_count_data = CountCars(camera_data)
    save_data(cam_count_data, csv_path=data_file)
    update_plot(data_file)


if __name__ == "__main__":
    # cam_count_data = CountCars(camera_data)
    # save_data(cam_count_data, csv_path=data_file)
    # update_plot(data_file)

    scheduler = BackgroundScheduler()
    scheduler.add_job(job, 'interval', minutes=1)
    scheduler.start()
    try:
        while True:
            time.sleep(10)
    except (KeyboardInterrupt, SystemExit):
        scheduler.shutdown()
        print("Stopped.")