import mysql.connector
from mysql.connector import pooling

db_pool = pooling.MySQLConnectionPool(
    pool_name="airfare_pool",
    pool_size=5,
    host="127.0.0.1",
    port=3306,
    user="root",
    password="Poss1ble@10",
    database="airfare_db"
)

def get_db_connection():
    return db_pool.get_connection()