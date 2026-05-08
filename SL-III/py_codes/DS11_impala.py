# Auto-generated from DS11_impala.ipynb

# %% [markdown] cell 1
# <center>
# <h1> Lab Assignment 11 </h1>
# </center>

# %% [markdown] cell 2
# ## Problem Statement:
# Create databases and tables, insert small amounts of data, and run simple queries using Impala

# %% [markdown] cell 3
# ## Implementation:

# %% cell 4
# Importing Packages

from impala.dbapi import connect
import pandas as pd

# %% cell 5
from impala.dbapi import connect

conn = connect(host='192.168.1.10', port=21050)
cursor = conn.cursor()

print("Connected Successfully")

# %% cell 6
# create database
cursor.execute("CREATE DATABASE IF NOT EXISTS lab11_db")
cursor.execute("USE lab11_db")
print("Database selected!")

# %% cell 7
# create table
cursor.execute("""
CREATE TABLE IF NOT EXISTS students (
    student_id INT,
    name STRING,
    age INT,
    year STRING,
    course STRING,
    marks FLOAT
)
""")

print("Table 'students' created!")

# %% cell 8
# insert data
cursor.execute("INSERT INTO students VALUES (1, 'Hemal', 21, 'TE', 'AI', 85.5)")
cursor.execute("INSERT INTO students VALUES (2, 'Amit', 22, 'BE', 'DS', 78.0)")
cursor.execute("INSERT INTO students VALUES (3, 'Archita', 22, 'TE', 'AI', 92.3)")
cursor.execute("INSERT INTO students VALUES (4, 'Samu', 21, 'TE', 'CS', 91.8)")
cursor.execute("INSERT INTO students VALUES (5, 'Prutha', 20, 'SE', 'CS', 96.5)")

print("Data inserted successfully!")

# %% cell 9
# display all data
df = pd.read_sql("SELECT * FROM students", conn)
df

# %% cell 10
# select specific colums
df = pd.read_sql("SELECT name, course FROM students", conn)
df

# %% cell 11
# filter query
df = pd.read_sql("SELECT * FROM students WHERE marks > 80", conn)
df

# %% cell 12
# aggregate function
df = pd.read_sql("SELECT AVG(marks) AS average_marks FROM students", conn)
df

# %% cell 13
# update data
cursor.execute("""
UPDATE students
SET marks = 70
WHERE student_id = 2
""")

df = pd.read_sql("SELECT * FROM students", conn)
df

# %% cell 14
# delete data
cursor.execute("DELETE FROM students WHERE student_id = 2")

df = pd.read_sql("SELECT * FROM students", conn)
df

# %% cell 15
# drop table
cursor.execute("DROP TABLE students")
print("Table dropped successfully!")

# %% cell 16
# close connection
conn.close()
print("Connection closed!")
