import json
import math
import threading
import time
from collections import defaultdict

import numpy as np
import paho.mqtt.client as mqtt

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn


# ============================================================
# CONFIG
# ============================================================

BROKER_HOST = "127.0.0.1"
BROKER_PORT = 1883

TOPIC = "vibrafaauna/farm/FARM_01/sensor"

HOST = "127.0.0.1"
PORT = 8001

FARM_ID = "FARM_01"


# ============================================================
# SENSOR POSITIONS
# ============================================================

SENSOR_POSITIONS = {
    "SEIS_01": (0.0, 0.0),
    "SEIS_02": (10.0, 0.0),
    "SEIS_03": (5.0, 10.0),
}


# ============================================================
# GLOBAL STATE
# ============================================================

latest_localization = {
    "detected": False,
    "method": "waiting",
    "estimated_x": None,
    "estimated_y": None,
    "ground_truth_x": None,
    "ground_truth_y": None,
    "localization_error_m": None,
    "residual_m": None,
    "confidence": 0.0,
    "sensor_count": 0,
    "truth_consistency_error_m": None,
    "animal_sequence": None,
    "sensor_measurements": {},
}

latest_sensors = {}

metrics = {
    "samples": 0,
    "mae_m": 0.0,
    "rmse_m": 0.0,
    "max_error_m": 0.0,
}

error_history = []

sequence_buffers = defaultdict(dict)

lock = threading.Lock()

mqtt_connected = False


# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(
    title="VibraFauna Backend",
    version="1.0.0",
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# DISTANCE EQUATION
# ============================================================

def distance(px, py, sx, sy):
    return math.sqrt(
        (px - sx) ** 2 +
        (py - sy) ** 2
    )


# ============================================================
# TRILATERATION
# ============================================================

def trilaterate(measurements):
    """
    Least-squares 2D trilateration.

    measurements:
    {
        "SEIS_01": {
            "sensor_x": ...,
            "sensor_y": ...,
            "distance_m": ...
        },
        ...
    }
    """

    if len(measurements) < 3:
        return None

    sensors = list(measurements.values())

    x1 = sensors[0]["sensor_x"]
    y1 = sensors[0]["sensor_y"]
    r1 = sensors[0]["distance_m"]

    A = []
    b = []

    for s in sensors[1:]:
        xi = s["sensor_x"]
        yi = s["sensor_y"]
        ri = s["distance_m"]

        A.append([
            2.0 * (xi - x1),
            2.0 * (yi - y1),
        ])

        b.append(
            (r1 ** 2 - ri ** 2)
            + (xi ** 2 - x1 ** 2)
            + (yi ** 2 - y1 ** 2)
        )

    A = np.asarray(A, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    try:
        solution, _, _, _ = np.linalg.lstsq(
            A,
            b,
            rcond=None,
        )

        x = float(solution[0])
        y = float(solution[1])

        return x, y

    except Exception as exc:
        print("Trilateration error:", exc)
        return None


# ============================================================
# RESIDUAL CALCULATION
# ============================================================

def calculate_residual(x, y, measurements):
    errors = []

    for s in measurements.values():

        predicted = distance(
            x,
            y,
            s["sensor_x"],
            s["sensor_y"],
        )

        actual = s["distance_m"]

        errors.append(
            abs(predicted - actual)
        )

    if not errors:
        return 999.0

    return float(
        np.mean(errors)
    )


# ============================================================
# CONFIDENCE
# ============================================================

def calculate_confidence(
    residual,
    sensor_count,
):
    if sensor_count <= 0:
        return 0.0

    sensor_factor = min(
        sensor_count / 3.0,
        1.0,
    )

    residual_factor = math.exp(
        -residual * 5.0
    )

    confidence = (
        sensor_factor *
        residual_factor
    )

    return float(
        max(
            0.0,
            min(
                confidence,
                0.9999,
            ),
        )
    )


# ============================================================
# PROCESS SYNCHRONIZED EVENT
# ============================================================

def process_sequence(sequence):
    global latest_localization
    global metrics

    measurements_raw = sequence_buffers.get(
        sequence,
        {}
    )

    if len(measurements_raw) < 3:
        return

    measurements = {}

    ground_truth_x = None
    ground_truth_y = None

    for sensor_id, payload in measurements_raw.items():

        sensor_position = SENSOR_POSITIONS.get(
            sensor_id
        )

        if sensor_position is None:
            continue

        sensor_x, sensor_y = sensor_position

        raw_distance = payload.get(
            "distance_m"
        )

        if raw_distance is None:
            continue

        measurements[sensor_id] = {
            "sensor_x": float(sensor_x),
            "sensor_y": float(sensor_y),
            "distance_m": float(raw_distance),
            "rms": float(
                payload.get("rms", 0.0)
            ),
        }

        if (
            payload.get("animal_x") is not None
            and payload.get("animal_y") is not None
        ):
            ground_truth_x = float(
                payload["animal_x"]
            )

            ground_truth_y = float(
                payload["animal_y"]
            )

    if len(measurements) < 3:
        return

    result = trilaterate(
        measurements
    )

    if result is None:
        return

    estimated_x, estimated_y = result

    residual = calculate_residual(
        estimated_x,
        estimated_y,
        measurements,
    )

    confidence = calculate_confidence(
        residual,
        len(measurements),
    )

    localization_error = None
    truth_consistency_error = None

    if (
        ground_truth_x is not None
        and ground_truth_y is not None
    ):

        localization_error = distance(
            estimated_x,
            estimated_y,
            ground_truth_x,
            ground_truth_y,
        )

        truth_consistency_error = (
            localization_error
        )

        error_history.append(
            localization_error
        )

        if len(error_history) > 10000:
            del error_history[:-10000]

        errors_np = np.asarray(
            error_history,
            dtype=np.float64,
        )

        metrics["samples"] = int(
            len(errors_np)
        )

        metrics["mae_m"] = float(
            np.mean(errors_np)
        )

        metrics["rmse_m"] = float(
            np.sqrt(
                np.mean(
                    errors_np ** 2
                )
            )
        )

        metrics["max_error_m"] = float(
            np.max(errors_np)
        )

    latest_localization = {
        "detected": True,
        "method": "synchronized_trilateration",

        "estimated_x": round(
            estimated_x,
            4,
        ),

        "estimated_y": round(
            estimated_y,
            4,
        ),

        "ground_truth_x": (
            round(
                ground_truth_x,
                4,
            )
            if ground_truth_x is not None
            else None
        ),

        "ground_truth_y": (
            round(
                ground_truth_y,
                4,
            )
            if ground_truth_y is not None
            else None
        ),

        "localization_error_m": (
            round(
                localization_error,
                4,
            )
            if localization_error is not None
            else None
        ),

        "residual_m": round(
            residual,
            4,
        ),

        "confidence": round(
            confidence,
            4,
        ),

        "sensor_count": len(
            measurements
        ),

        "truth_consistency_error_m": (
            round(
                truth_consistency_error,
                4,
            )
            if truth_consistency_error
            is not None
            else None
        ),

        "animal_sequence": sequence,

        "sensor_measurements": measurements,
    }


# ============================================================
# MQTT CALLBACKS
# ============================================================

def on_connect(
    client,
    userdata,
    flags,
    rc,
):
    global mqtt_connected

    if rc == 0:
        mqtt_connected = True

        print(
            f"[MQTT] Connected to "
            f"{BROKER_HOST}:{BROKER_PORT}"
        )

        client.subscribe(
            TOPIC
        )

        print(
            f"[MQTT] Subscribed: {TOPIC}"
        )

    else:
        mqtt_connected = False

        print(
            f"[MQTT] Connection failed "
            f"rc={rc}"
        )


def on_disconnect(
    client,
    userdata,
    rc,
):
    global mqtt_connected

    mqtt_connected = False

    print(
        f"[MQTT] Disconnected rc={rc}"
    )


def on_message(
    client,
    userdata,
    msg,
):
    try:

        payload = json.loads(
            msg.payload.decode(
                "utf-8"
            )
        )

    except Exception as exc:

        print(
            "[MQTT] Invalid JSON:",
            exc,
        )

        return

    sensor_id = payload.get(
        "sensor_id"
    )

    if not sensor_id:
        return

    now = time.time()

    with lock:

        latest_sensors[
            sensor_id
        ] = {
            "sensor_id": sensor_id,
            "farm_id": payload.get(
                "farm_id",
                FARM_ID,
            ),
            "event": payload.get(
                "event",
                "unknown",
            ),
            "x": payload.get(
                "x",
                0.0,
            ),
            "y": payload.get(
                "y",
                0.0,
            ),
            "z": payload.get(
                "z",
                0.0,
            ),
            "rms": payload.get(
                "rms",
                0.0,
            ),
            "distance_m": payload.get(
                "distance_m"
            ),
            "animal_id": payload.get(
                "animal_id"
            ),
            "animal_x": payload.get(
                "animal_x"
            ),
            "animal_y": payload.get(
                "animal_y"
            ),
            "animal_sequence": payload.get(
                "animal_sequence"
            ),
            "sample_rate_hz": payload.get(
                "sample_rate_hz"
            ),
            "sequence": payload.get(
                "sequence"
            ),
            "last_seen": now,
            "active": True,
        }

        animal_sequence = payload.get(
            "animal_sequence"
        )

        if animal_sequence is not None:

            sequence_buffers[
                int(animal_sequence)
            ][sensor_id] = payload

            process_sequence(
                int(animal_sequence)
            )

        # Remove old buffers
        if len(sequence_buffers) > 1000:

            oldest = sorted(
                sequence_buffers.keys()
            )[:500]

            for seq in oldest:
                sequence_buffers.pop(
                    seq,
                    None,
                )


# ============================================================
# MQTT CLIENT
# ============================================================

mqtt_client = mqtt.Client(
    mqtt.CallbackAPIVersion.VERSION1,
    client_id="vibrafaauna_backend",
)

mqtt_client.on_connect = on_connect
mqtt_client.on_disconnect = on_disconnect
mqtt_client.on_message = on_message


def mqtt_loop():
    try:

        print(
            "[MQTT] Connecting..."
        )

        mqtt_client.connect(
            BROKER_HOST,
            BROKER_PORT,
            keepalive=60,
        )

        mqtt_client.loop_forever()

    except Exception as exc:

        print(
            "[MQTT] Fatal error:",
            exc,
        )


# ============================================================
# API ROUTES
# ============================================================

@app.get("/health")
def health():

    with lock:

        active_sensors = sum(
            1
            for sensor in latest_sensors.values()
            if sensor.get("active")
        )

    return {
        "status": "ok",
        "mqtt_connected": mqtt_connected,
        "active_sensors": active_sensors,
        "matched_synchronized_updates": metrics[
            "samples"
        ],
    }


@app.get("/api/localization")
def localization():

    with lock:

        return JSONResponse(
            content={
                **latest_localization
            }
        )


@app.get("/api/metrics")
def api_metrics():

    with lock:

        return JSONResponse(
            content={
                **metrics
            }
        )


@app.get("/api/sensors")
def sensors():

    now = time.time()

    result = {}

    with lock:

        for sensor_id in SENSOR_POSITIONS:

            sensor = latest_sensors.get(
                sensor_id
            )

            if sensor is None:

                result[
                    sensor_id
                ] = {
                    "sensor_id": sensor_id,
                    "sensor_x": SENSOR_POSITIONS[
                        sensor_id
                    ][0],
                    "sensor_y": SENSOR_POSITIONS[
                        sensor_id
                    ][1],
                    "active": False,
                }

                continue

            age = (
                now
                - sensor.get(
                    "last_seen",
                    now,
                )
            )

            result[
                sensor_id
            ] = {
                **sensor,
                "sensor_x": SENSOR_POSITIONS[
                    sensor_id
                ][0],
                "sensor_y": SENSOR_POSITIONS[
                    sensor_id
                ][1],
                "active": age < 2.0,
                "age_s": round(
                    age,
                    3,
                ),
            }

    return JSONResponse(
        content=result
    )


@app.get("/api/state")
def state():

    now = time.time()

    with lock:

        sensors_state = {}

        for sensor_id in SENSOR_POSITIONS:

            sensor = latest_sensors.get(
                sensor_id
            )

            if sensor is None:

                sensors_state[
                    sensor_id
                ] = {
                    "sensor_id": sensor_id,
                    "sensor_x": SENSOR_POSITIONS[
                        sensor_id
                    ][0],
                    "sensor_y": SENSOR_POSITIONS[
                        sensor_id
                    ][1],
                    "active": False,
                }

                continue

            age = (
                now
                - sensor.get(
                    "last_seen",
                    now,
                )
            )

            sensors_state[
                sensor_id
            ] = {
                **sensor,
                "sensor_x": SENSOR_POSITIONS[
                    sensor_id
                ][0],
                "sensor_y": SENSOR_POSITIONS[
                    sensor_id
                ][1],
                "active": age < 2.0,
                "age_s": round(
                    age,
                    3,
                ),
            }

        return JSONResponse(
            content={
                "localization": {
                    **latest_localization
                },
                "sensors": sensors_state,
                "metrics": {
                    **metrics
                },
                "mqtt": {
                    "connected": mqtt_connected,
                    "broker": BROKER_HOST,
                    "port": BROKER_PORT,
                    "topic": TOPIC,
                },
            }
        )


# ============================================================
# START SERVER
# ============================================================

if __name__ == "__main__":

    mqtt_thread = threading.Thread(
        target=mqtt_loop,
        daemon=True,
    )

    mqtt_thread.start()

    print(
        "============================================"
    )

    print(
        "       VIBRAFAUNA BACKEND"
    )

    print(
        "============================================"
    )

    print(
        f"MQTT : {BROKER_HOST}:{BROKER_PORT}"
    )

    print(
        f"TOPIC: {TOPIC}"
    )

    print(
        f"API  : http://{HOST}:{PORT}"
    )

    print(
        "============================================"
    )

    uvicorn.run(
        app,
        host=HOST,
        port=PORT,
        log_level="info",
    )
