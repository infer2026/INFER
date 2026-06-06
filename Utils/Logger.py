import traceback
from enum import IntEnum

class LogLevel(IntEnum):
    DEBUG = 0
    INFO = 1
    WARNING = 2
    ERROR = 3


class Logger:
    _log_level = LogLevel.INFO

    @staticmethod
    def set_log_level(log_level: LogLevel):
        Logger._log_level = log_level

    @staticmethod
    def Debug(msg: str):
        if Logger._log_level <= LogLevel.DEBUG:
            print('DEBUG: ' + msg)

    @staticmethod
    def Log(msg: str):
        print(msg)

    @staticmethod
    def Info(msg: str):
        if Logger._log_level <= LogLevel.INFO:
            print('INFO: ' + msg)

    @staticmethod
    def Error(msg: str, ex: Exception = None):
        if Logger._log_level <= LogLevel.ERROR:
            print('ERROR: ' + msg)
            print('Exception: ' + str(ex))
            traceback.print_stack()

    @staticmethod
    def Warn(msg: str):
        if Logger._log_level <= LogLevel.WARNING:
            print(f'WARN: {msg}')