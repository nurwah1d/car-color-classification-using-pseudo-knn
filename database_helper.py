import sqlite3
from colorama import Fore


class DBHelper:

    # Constructor
    def __init__(self, dbname="store/car_dataset_db.db"):
        self.db = sqlite3.connect(dbname)

        # cursor
        self.cursor = self.db.cursor()

        # Init variabel
        self._sql = "SELECT *"
        self._table_name = ""
        self._columns = "*"
        self._where_params = ""
        self._join_params = ""
        self._order_by = ""
        self._limit = ""
        return

    def create(self, tbname, columns):
        columns_join = ",".join(columns)
        sql = " ".join(["CREATE TABLE IF NOT EXISTS",
                       tbname, "(", columns_join, ")"])

        # sql = "CREATE TABLE IF NOT EXISTS " + \
        #     tbname + " (" + columns_join + ");"
        # print(Fore.CYAN + "> Create table: %s" % sql + Fore.RESET)
        self.cursor.execute(sql)
        self.db.commit()

    def table(self, tbname):
        self._table_name = tbname
        self._sql = " ".join([self._sql, "FROM", tbname])
        return self

    def insertOne(self, columns="", params=""):
        # sql = "INSERT INTO " + self.table_name + " " + columns + " VALUES " + params
        sql = self._joinString(
            ["INSERT INTO", self._table_name, columns, "VALUES", params])
        # print(Fore.CYAN + "> Insert data: %s" % sql + Fore.RESET)
        self.cursor.execute(sql)
        self.db.commit()
        return self.cursor.lastrowid

    def update(self, columns, key, value, opr="="):
        sql = self._joinString(
            ["UPDATE", self._table_name, "SET", columns, "WHERE", key, opr, str(value)])
        print(Fore.MAGENTA + "> Update table: %s : %s" %
              (self._table_name, sql) + Fore.RESET)
        self.cursor.execute(sql)
        self.db.commit()

    def select(self, columns):
        self._sql = " ".join(["SELECT", columns, "FROM", self._table_name])
        return self

    def where(self, key, value, opr):
        if not self._where_params:
            self._sql = self._joinString([self._sql, "WHERE", key, opr, value])
            self._where_params = self._joinString([key, opr, value])
        else:
            self._sql = self._joinString(
                [self._sql, "OR WHERE", key, opr, value])
        return self

    def orWhere(self, key, value, opr):
        self._sql = self._joinString([self._sql, "OR WHERE", key, opr, value])
        return self

    def andWhere(self, key, value, opr):
        self._sql = self._joinString([self._sql, "AND WHERE", key, opr, value])
        return self

    def orderBy(self, column, opr="ASC"):
        self._sql = self._joinString([self._sql, "ORDER BY", column, opr])
        return self

    def join(self, tbname, key_tabel_1, key_tabel_2, opr="INNER"):
        self._sql = self._joinString(
            [self._sql, opr, "JOIN", tbname, "ON", key_tabel_1, "=", key_tabel_2])
        return self

    def limit(self, lim=1000):
        self._sql = self._joinString([self._sql, "LIMIT", str(lim)])
        return self

    def findAll(self):
        print(Fore.CYAN + "> Select data: %s" % self._sql + Fore.RESET)
        self.cursor.execute(self._sql)
        return self.cursor.fetchall()

    def findOne(self):
        # print(Fore.CYAN + "> Select data: %s" % self._sql + Fore.RESET)
        self.cursor.execute(self._sql)
        result = self.cursor.fetchone()
        id_sesult = result[0]
        return result, id_sesult

    def deleteDataTable(self, tbname):
        sql = "DELETE FROM " + tbname
        print(Fore.CYAN + "> Delete data: %s" % sql + Fore.RESET)
        self.cursor.execute(sql)
        self.db.commit()

    def dropTable(self, tbname):
        sql = "DROP TABLE IF EXISTS " + tbname
        print(Fore.CYAN + "> Drop tabel: %s" % sql + Fore.RESET)
        self.cursor.execute(sql)
        self.db.commit()

    # Close connection database
    def close(self):
        self.db.close()

    def _joinString(self, params):
        return " ".join(params)
