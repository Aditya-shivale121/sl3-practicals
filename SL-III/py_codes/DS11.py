# Auto-generated from DS11.ipynb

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
import sqlite3
import pandas as pd

# %% cell 5
# Connecting to the Impla Server
conn = sqlite3.connect(':memory:')
cursor = conn.cursor()

print("Database created successfully!")

# %% cell 6
# create table
cursor.execute("""
CREATE TABLE students (
    student_id INTEGER,
    name TEXT,
    age INTEGER,
    year TEXT,
    course TEXT,
    marks REAL
)
""")

print("Table 'students' created!")

# %% cell 7
# insert data
students_data = [
    (1, 'Hemal', 21, "TE", 'AI', 85.5),
    (2, 'Amit', 22, "BE", 'DS', 78.0),
    (3, 'Archita', 22, "TE",'AI', 92.3),
    (4, 'Samu', 21, "TE", 'CS', 91.8),
    (5, 'Prutha', 20, "SE" ,'CS', 96.5)
]

cursor.executemany("INSERT INTO students VALUES (?, ?, ?, ?, ?, ?)", students_data)

conn.commit()
print("Data inserted successfully!")

# %% cell 8
# display all data
df = pd.read_sql_query("SELECT * FROM students", conn)
df

# %% cell 9
# display specific columns
df = pd.read_sql_query("SELECT name, course FROM students", conn)
df

# %% cell 10
# filter query
df = pd.read_sql_query("SELECT * FROM students WHERE marks > 80", conn)
df

# %% cell 11
# aggregate function
df = pd.read_sql_query("SELECT AVG(marks) AS average_marks FROM students", conn)
df

# %% cell 12
# update data
cursor.execute("""
UPDATE students
SET marks = 70
WHERE student_id = 2
""")

conn.commit()

df = pd.read_sql_query("SELECT * FROM students", conn)
df

# %% cell 13
# delete data
cursor.execute("DELETE FROM students WHERE student_id = 2")

conn.commit()

df = pd.read_sql_query("SELECT * FROM students", conn)
df

# %% cell 14
# drop table
cursor.execute("DROP TABLE students")
print("Table dropped successfully!")

# %% cell 15
# close connection
conn.close()
print("Connection closed!")
