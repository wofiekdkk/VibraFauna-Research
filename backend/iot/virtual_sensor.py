import json
import math
import random
import time
import paho.mqtt.client as mqtt

BROKER = "127.0.0.1"
PORT = 1883
TOPIC = "vibrafaauna/farm/FARM_01/sensor"

SENSORS = {
    "SEIS_01": (0, 0),
    "SEIS_02": (10, 0),
    "SEIS_03": (20, 0),
    "SEIS_04": (0, 10),
    "SEIS_05": (10, 10),
    "SEIS_06": (20, 10),
    "SEIS_07": (0, 20),
    "SEIS_08": (10, 20),
    "SEIS_09": (20, 20),
    "SEIS_10": (10, 30),
}

FS = 50
INTERVAL = 1 / FS

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.connect(BROKER, PORT, 60)
client.loop_start()

print("VibraFauna virtual seismic network")
print(f"MQTT broker: {BROKER}:{PORT}")
print(f"Active sensors: {len(SENSORS)}")

sequence = 0

try:
    while True:
        t = time.time()

        # Shared simulated ground event.
        event_x = 10 + 5 * math.sin(t * 0.45)
        event_y = 12 + 4 * math.sin(t * 0.28)

        for sensor_id, (sx, sy) in SENSORS.items():

            distance = math.sqrt(
                (event_x - sx) ** 2 +
                (event_y - sy) ** 2
            )

            # Signal gets weaker with distance.
            strength = max(0.05, 1.0 - distance / 40)

            rms = (
                8
                + 45 * strength
                + random.uniform(-2.0, 2.0)
            )

            payload = {
                "farm_id": "FARM_01",
                "sensor_id": sensor_id,
                "event": "GROUND_ACTIVITY",
                "x": sx,
                "y": sy,
                "z": 0,
                "rms": round(rms, 3),
                "animal_id": "COW_01",
                "animal_x": round(event_x, 3),
                "animal_y": round(event_y, 3),
                "distance_m": round(distance, 3),
                "pos_x": sx,
                "pos_y": sy,
                "sample_rate_hz": FS,
                "sequence": sequence,
            }

            client.publish(
                TOPIC,
                json.dumps(payload),
                qos=0
            )

        sequence += 1
        time.sleep(INTERVAL)

except KeyboardInterrupt:
    print("\nStopping virtual sensor network...")
finally:
    client.loop_stop()
    client.disconnect()
