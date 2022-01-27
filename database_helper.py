import sqlite3


class DBHelper:

    # Constructor
    def __init__(self, dbname="store/car_dataset_db.db"):
        self.db = sqlite3.connect(dbname)

        # cursor
        self.cursor = self.db.cursor()

        # Init variabel
        self.table_name = ""
        self.columns = "*"
        self.param_where = ""
        self.sql_full = ""
        return

    def create(self, tbname, columns):
        columns_join = ",".join(columns)

        sql = "CREATE TABLE IF NOT EXISTS " + \
            tbname + " (" + columns_join + ");"

        self.cursor.execute(sql)
        self.db.commit()

    def insertOne(self, columns="", params=""):
        sql = "INSERT INTO " + self.table_name + " " + columns +\
            " VALUES " + params
        self.cursor.execute(sql)
        self.db.commit()

    def table(self, tbname):
        self.table_name = tbname
        return self

    def select(self, cols):
        self.columns = cols
        return self

    def where(self, key, value, opr):
        if self.param_where == "":
            self.param_where += " WHERE " + key + " " + opr + " " + value
        else:
            self.param_where += " OR " + key + " " + opr + " " + value
        return self

    def orWhere(self, key, value, opr):
        if self.param_where != "":
            self.param_where += " OR " + key + " " + opr + " " + value
        return self

    def andWhere(self, key, value, opr):
        if self.param_where != "":
            self.param_where += " AND " + key + " " + opr + " " + value
        return self

    def findAll(self):
        sql = "SELECT " + self.columns + " FROM " + self.table_name

        # Cek ada kondisi atau tidak
        if self.param_where != "":
            sql += self.param_where

        print(sql)
        self.cursor.execute(sql)
        return self.cursor.fetchall()

    def deleteDataTable(self, tbname):
        sql = "DELETE FROM " + tbname
        self.cursor.execute(sql)
        self.db.commit()

    def dropTable(self, tbname):
        sql = "DROP TABLE IF EXISTS " + tbname
        self.cursor.execute(sql)
        self.db.commit()

    # Close connection database
    def close(self):
        self.db.close()
