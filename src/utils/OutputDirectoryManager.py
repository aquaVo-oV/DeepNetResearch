import pathlib
import datetime
import os

import typing

class OutputDirectoryManager():
    """
        実行毎に出力するディレクトリを管理
    """
    def __init__(
            self,
            output_dir: typing.Union[pathlib.Path, str],
            ) -> None:
        
        if isinstance(output_dir, str):
            output_dir = pathlib.Path(output_dir)
        
        start_time = datetime.datetime.now()
        file_name = start_time.strftime("%Y%m%d%H%M%S")
        file_dir = output_dir / file_name
        self.__directory = file_dir
        self.__latest = output_dir / "latest"
        self.__previous = self.__directory / "previous"
        
        #ログ用ディレクトリの生成
        os.makedirs(self.__directory, exist_ok= True)
        try :
            name = os.name
            if name == "nt":
                if self.__latest.exists():
                    self.__latest.rename(self.__previous)
                import _winapi
                _winapi.CreateJunction(
                    str(self.__directory),
                    str(self.__latest)
                )
            elif name == "posix":
                if self.__latest.is_symlink():
                    self.__latest.rename(self.__previous)
                
                self.__latest.symlink_to(self.__directory.absolute())

        except Exception as e:
            print(e.args)
            print("Warning: failed to create symbolic link.")
            
    def call(self, f, *args, **kwd):
        return f(
            directory = self.__directory,
            *args,
            **kwd
        )
        
    @property
    def directory(self):
        return self.__directory
        
    def save_file(self, filename: str, content: str) -> None:
        """ファイルを出力ディレクトリに保存する"""
        filepath = self.__directory / filename
        with open(filepath, mode="w") as f:
            f.write(content)


"""
    old-version

    def add(self, name:str, f):
        setattr(self, name, f)
    
    def call(self, name:str, *args, **kwd):
        return getattr(self, name)(
            directory = self.__directory,
            *args,
            **kwd
        )
    
    def direct_call(self, f, *args, **kwd):
        return f(
            directory = self.__directory,
            *args,
            **kwd
        )
"""