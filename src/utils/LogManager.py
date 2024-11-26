import pathlib
import datetime
import os

class LogManager():
    def __init__(
            self,
            to_term: bool,
            to_file: bool,
            directory: pathlib.Path = None,
            filename: str = None,
            sep: str = " | "
            ) -> None:
        
        self.to_term = to_term
        self.to_file = to_file
        self.sep = sep
        self.directory = directory

        if to_file and filename is None:
            starttime = datetime.datetime.now()
            filename = starttime.strftime("%F%H%M%S")
        
        self.filepath = directory / filename
        self.filename = filename

        if to_file and directory is None:
            directory = pathlib.Path("")

        if to_file and not directory.exists():
            os.makedirs(directory, exist_ok= True)

        self.__headers = []
        self.__footers = []

    def add_header(self, item):
        self.__headers.append(item)

    def add_footer(self, item):
        self.__footers.append(item)

    def pop_header(self, index: int = -1):
        return self.__headers.pop(index)

    def pop_footer(self, index: int = -1):
        return self.__footers.pop(index)

    def expand(self, itrable):
        return "".join(self.sep + str(datum) for datum in itrable)
            
    @property
    def header(self) -> str:
        return self.expand(self.__headers)

    @property
    def footer(self) -> str:
        return self.expand(self.__footers)
    
    def print(self, *items):
        item_msg = self.expand(items)
        msg = self.header + item_msg + self.footer + self.sep
        if self.to_term:
            print(msg)
        if self.to_file:
            with open(self.filepath, "a") as f:
                print(msg, file= f)

    def echo(self, *items):
        msg = self.expand(items)
        if self.to_term:
            print(msg)
        if self.to_file:
            with open(self.filepath, "a") as f:
                print(msg, file= f)
    