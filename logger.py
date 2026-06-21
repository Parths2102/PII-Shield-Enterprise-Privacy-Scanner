import json
import sqlite3


conn = sqlite3.connect("pii_logs.db", check_same_thread=False)
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT,
    data TEXT
)
""")
conn.commit()



def save_log(log):

    
    try:
        with open("logs.json", "r") as f:
            data = json.load(f)
    except:
        data = []

    data.append(log)

    with open("logs.json", "w") as f:
        json.dump(data, f, indent=4)


    
    cursor.execute(
        "INSERT INTO logs (timestamp, data) VALUES (?, ?)",
        (log["timestamp"], json.dumps(log))
    )
    conn.commit()