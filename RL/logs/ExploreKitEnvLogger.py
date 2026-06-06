import copy
import os
from abc import ABC, abstractmethod
from contextlib import contextmanager
from datetime import datetime


class BaseLogger(ABC):
    def __init__(self):
        self._eval_mode = False
    @abstractmethod
    def write_to_line(self, cols: list):
        pass

    @abstractmethod
    def end_line_partially(self):
        pass

    @abstractmethod
    def end_line(self):
        pass

    @abstractmethod
    def finish_log(self):
        pass
    # region evaluation
    # def logger_eval_mode_context(self, func):
    #     @contextmanager
    #     def wrapper(*args, **kwargs):
    #         self.eval_mode = True
    #         func(*args, **kwargs)
    #         self.eval_mode = False
    #     return wrapper
    @contextmanager
    def logger_eval_mode_context(self):
        self._eval_mode = True
        yield
        self._eval_mode = False

    # @staticmethod
    # def _check_if_eval_mode(func):
    #     def wrapper(*args, **kwargs):
    #         self = args[0]
    #         if self._eval_mode:
    #             return
    #         func(*args, **kwargs)
    #     return wrapper
    # endregion

class NoOpLogger(BaseLogger):
    def __init__(self, _save_folder: str, _prefix: str = None):
        super().__init__()

    def write_to_line(self, cols: list):
        pass

    def end_line_partially(self):
        pass

    def end_line(self):
        pass

    def finish_log(self) -> str:
        return ''

class EKLazyLogger(BaseLogger):

    def __init__(self, save_folder: str, prefix: str = None, now: datetime = None):
        self.save_folder = save_folder
        self.line = []
        self.lines = []
        self.start_time = now if now is not None else datetime.now()
        self.prefix = f'{prefix}_' if prefix else ''
        super().__init__()

    # @BaseLogger._check_if_eval_mode
    def write_to_line(self, cols: list):
        if self._eval_mode:
            return
        self.line.extend(cols)

    def end_line_partially(self):
        if len(self.line) == 0:
            return
        self.lines.append(copy.copy(self.line))

    def end_line(self):
        if len(self.line) == 0:
            return
        self.lines.append(self.line)
        self.line = []

    # returns the filepath of the log file
    def finish_log(self) -> str:
        if len(self.line) != 0:
            self.end_line()
        if len(self.lines) == 0:
            max_len = 0
        else:
            max_len = max(len(line) for line in self.lines)

        for i, line in enumerate(self.lines):
            num_of_blanks = max_len - len(line)
            self.lines[i] = line[:-1] + ['none']*num_of_blanks + [line[-1]]

        start = self.start_time.strftime("%H:%M")
        end = datetime.now().strftime("%H:%M")
        filename = os.path.join(self.save_folder, f'log_{self.prefix}{start}_{end}.txt')
        os.makedirs(self.save_folder, exist_ok=True)
        with open(filename, 'w') as f:
            for line in self.lines:
                f.write(', '.join(map(str, line)) + os.linesep)

        self.lines.clear()
        return filename

class EKStreamLogger(BaseLogger):
    _flush_limit = 100
    def __init__(self, save_folder: str, prefix: str = None, now: datetime = None):
        self.save_folder = save_folder
        self.line = []
        self.start_time = now if now is not None else datetime.now()
        self._flush_counter = 0

        prefix = f'{prefix}_' if prefix else ''
        start = self.start_time.strftime("%H:%M")
        self.filename = os.path.join(self.save_folder, f'log_{prefix}{start}.txt')
        os.makedirs(save_folder, exist_ok=True)
        self.f = open(self.filename, 'w')
        super().__init__()

    def write_to_line(self, cols: list):
        if self._eval_mode:
            return
        # Store string copies only to avoid retaining references to large env objects
        self.line.extend(str(c) for c in cols)

    def end_line_partially(self):
        if len(self.line) == 0:
            return
        self.f.write(', '.join(self.line) + os.linesep)
        self._flush_counter += 1
        if self._flush_counter == self._flush_limit:
            self._flush_counter = 0
            self.f.flush()

    def end_line(self):
        if len(self.line) == 0:
            return
        self.end_line_partially()
        self.line.clear()

    # returns the filepath of the log file
    def finish_log(self) -> str:
        if len(self.line) != 0:
            self.end_line()
        self.f.close()

        # start = self.start_time.strftime("%H:%M")
        end = datetime.now().strftime("%H:%M")
        new_file_name = self.filename.replace('.txt', '') + '_' + end + '.txt'
        os.rename(self.filename, new_file_name)
        return new_file_name

    def __str__(self):
        return ', '.join(map(str, self.line))

class StdoutLogger(BaseLogger):
    def __init__(self, name = '', now: datetime = None):
        self.line = []
        self.lines = []
        self.start_time = now if now is not None else datetime.now()
        self.name = name
        super().__init__()

    def write_to_line(self, cols: list):
        if self._eval_mode:
            return
        self.line.extend(cols)

    def end_line_partially(self):
        if len(self.line) == 0:
            return
        print(', '.join(map(str, self.line)))

    def end_line(self):
        if len(self.line) == 0:
            return
        print(', '.join(map(str, self.line)))
        self.line = []

    # returns the filepath of the log file
    def finish_log(self) -> str:
        if len(self.line) != 0:
            self.end_line()

        start = self.start_time.strftime("%H:%M")
        end = datetime.now().strftime("%H:%M")

        print(f'Logger "{self.name}" finished. started at {start} at {end}')

        return ''