MODEL_TYPES = ["lineal", "mlp", "cnn"]
CATEGORY_GROUPS = ["vehiculo", "peaton", "otros"]  # mapeados a 0, 1, 2
SEED = 42
DATA_VERSION = "nuscenes-mini-v1.0-split-v1"
TARGET_DEFAULT = "num_lidar_pts"
IMAGE_SIZE_STORED = 64

HEARTBEAT_INTERVAL_S = 2
HEARTBEAT_MISSED_LIMIT = 3  # el nodo pasa a DOWN a los 6 s sin latido
RPC_DEADLINE_S = 5
JOB_TIMEOUT_S = {"lineal": 180, "mlp": 600, "cnn": 900}
MAX_ATTEMPTS = 3

RETRY_MAX = 5
RETRY_BASE_S = 0.5
RETRY_FACTOR = 2.0
RETRY_CAP_S = 8.0

PULL_POLL_S = 1
BULKHEAD = {"lineal": 4, "mlp": 2, "cnn": 1}
NODE_MAX_TOTAL = 4

BREAKER_FAILS = 3
BREAKER_OPEN_S = 30

CKPT_EVERY_EPOCHS = 1
TOLERANCIA_REL = 0.001
