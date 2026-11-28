import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TRAIN_FILE = "data/KDDTrain+.txt"
TEST_FILE = "data/KDDTest+.txt"
BRAIN_FILE = "brain.pkl"

COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "attack", "level",
]

FEATURES = COLUMNS[:41]
CATEGORICAL_FEATURES = ["protocol_type", "service", "flag"]
NUMERIC_FEATURES = [c for c in FEATURES if c not in CATEGORICAL_FEATURES]

# the 5 classes to predict
CLASSES = ["Normal", "DoS", "Probe", "Access Attacks", "Privilege Attacks"]

dos_attacks = ['apache2','back','land','neptune','mailbomb','pod','processtable','smurf','teardrop','udpstorm','worm']
probe_attacks = ['ipsweep','mscan','nmap','portsweep','saint','satan']
access_attacks = ['ftp_write','guess_passwd','httptunnel','imap','multihop','named','phf','sendmail','snmpgetattack','snmpguess','spy','warezclient','warezmaster','xlock','xsnoop']
privilege_attacks = ['buffer_overflow','loadmodule','perl','ps','rootkit','sqlattack','xterm']

ATTACK_CATEGORY = {"normal": "Normal"}
for name in dos_attacks:
    ATTACK_CATEGORY[name] = "DoS"
for name in probe_attacks:
    ATTACK_CATEGORY[name] = "Probe"
for name in access_attacks:
    ATTACK_CATEGORY[name] = "Access Attacks"
for name in privilege_attacks:
    ATTACK_CATEGORY[name] = "Privilege Attacks"

def load(path):
    df = pd.read_csv(path, header=None, names=COLUMNS)

    for name in df["attack"].unique():
        if name not in ATTACK_CATEGORY:
            raise ValueError(f"'{name}' is missing from ATTACK_CATEGORY")

    df["category"] = df["attack"].map(ATTACK_CATEGORY)

    return df

def make_feature_prep():

    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False ), CATEGORICAL_FEATURES),
        ("num", StandardScaler(), NUMERIC_FEATURES),
    ])