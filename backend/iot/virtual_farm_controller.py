import json
import math
import time

import paho.mqtt.client as mqtt


BROKER = "127.0.0.1"
PORT = 1883

TOPIC = "vibrafaauna/farm/FARM_01/control/animal"


client = mqtt.Client(
    protocol=mqtt.MQTTv311,
    client_id="COW_CONTROLLER"
)


client.connect(
    BROKER,
    PORT,
    60
)

client.loop_start()


print("=" * 60)
print("VibraFauna Virtual Farm Controller")
print("=" * 60)
print("Broker:", f"{BROKER}:{PORT}")
print("Animal: COW_01")
print("Topic:", TOPIC)
print("=" * 60)


sequence = 0

try:

    while True:

        t = time.time()

        x = 5 + 4 * math.sin(
            t * 0.45
        )

        y = 5 + 3.5 * math.sin(
            t * 0.45 * 0.63 + 0.8
        )

        payload = {
            "farm_id": "FARM_01",
            "animal_id": "COW_01",
            "animal_type": "cow",
            "x": round(x, 3),
            "y": round(y, 3),
            "sequence": sequence
        }

        client.publish(
            TOPIC,
            json.dumps(payload)
        )

        print(
            f"COW_01 | "
            f"x={x:6.2f} | "
            f"y={y:6.2f} | "
            f"seq={sequence}"
        )

        sequence += 1

        time.sleep(0.5)

except KeyboardInterrupt:

    print("\nController stopped.")

finally:

    client.loop_stop()
    client.disconnect()
