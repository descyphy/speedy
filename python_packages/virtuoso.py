import os, asyncio, subprocess, time, atexit
from datetime import timedelta
import numpy as np


class Var():
    _scale_min = -18
    _scale_max = 12
    _scale_map = {
        'a': -18,
        'f': -15,
        'p': -12,
        'n': -9,
        'u': -6,
        'm': -3,
        '' : 0,
        'k': 3,
        'M': 6,
        'G': 9,
        'T': 12
    }
    _round_digits = 6

    # Create a new value
    def __init__(self, value):
        # Handle NoneType or empty values early
        if value is None:
            raise TypeError("Cannot create 'Var' from None. Expecting int, float, or str.")
        # Check if input is already Var
        if isinstance(value, Var):
            self._value = value._value
            self._scale = value._scale
            return
        # Check if input is already a number
        if isinstance(value, (int, float, np.int64)):
            temp_value = float(value)
        # Check if input is a string (to handle '10u')
        if isinstance(value, (str, np.str_)):
            value = value.strip()
            if not value:
                raise ValueError("Empty string passed to 'Var'")
            if len(value.split()) != 1:
                raise ValueError("Wrong string format passed to 'Var'")
            if value[:3] == 'NaN':
                raise ValueError("Unknown value passed to 'Var'")
            scale = value[-1]
            if scale in self._scale_map:
                try:
                    temp_value = float(value[:-1])*(10**self._scale_map[scale])
                except ValueError:
                    raise ValueError(f"Incorrect string format: '{value}'")
            else:
                try:
                    temp_value = float(value)
                except ValueError:
                    raise ValueError(f"Incorrect string format: '{value}'")

        # Internal logic to convert float to '10u' style string
        if temp_value == 0:
            self._value = 0
            self._scale = ""
            return
        magnitude = abs(temp_value)
        polarity = "-" if temp_value < 0 else ""
        
        current_scale = self._scale_min
        while current_scale < self._scale_max:
            if round(magnitude/(10**current_scale), self._round_digits) < 1000:
                magnitude = round(magnitude/(10**current_scale), self._round_digits)
                scale_char = [k for k, v in self._scale_map.items() if v == current_scale][0]
                self._value = float(f"{polarity}{magnitude}")
                self._scale = scale_char
                return
            else:
                current_scale += 3
        magnitude = round(magnitude/(10**current_scale), self._round_digits)
        scale_char = [k for k, v in self._scale_map.items() if v == current_scale][0]
        self._value = float(f"{polarity}{magnitude}")
        self._scale = scale_char
        return
    
    # Basic operations
    def __str__(self):
        return f"{self._value}{self._scale}"
    def __repr__(self):
        return f"Var({self.__str__()})"
    def __float__(self):
        return float(self._value*(10**self._scale_map[self._scale]))
    def __round__(self):
        return round(float(self._value*(10**self._scale_map[self._scale])))
    
    # Arithmetics
    def __add__(self, other):
        return Var(float(self) + float(other))
    def __sub__(self, other):
        return Var(float(self) - float(other))
    def __mul__(self, other):
        return Var(float(self) * float(other))
    def __truediv__(self, other):
        return Var(float(self) / float(other))
    def __eq__(self, other):
        return float(self) == float(other)
    def __ne__(self, other):
        return float(self) != float(other)
    def __gt__(self, other):
        return float(self) > float(other)
    def __ge__(self, other):
        return float(self) >= float(other)
    def __lt__(self, other):
        return float(self) < float(other)
    def __le__(self, other):
        return float(self) <= float(other)
    

class Virtuoso():     
    @classmethod
    async def live_timer(cls, stop_event):
        start_time = time.perf_counter()
        try:
            while not stop_event.is_set():
                elapsed = int(time.perf_counter() - start_time)
                time_str = str(timedelta(seconds=elapsed))
                print(f"Virtuoso: Time elapsed: {time_str}", end="\r", flush=True)
                await asyncio.sleep(0.5)
        except asyncio.CancelledError:
            pass

    @classmethod
    async def run_with_limit(cls, max_time, *tasks):
        stop_event = asyncio.Event()
        timer_task = asyncio.create_task(Virtuoso.live_timer(stop_event))
        try:
            results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=max_time)
            return results
        except asyncio.TimeoutError:
            raise
        finally:
            stop_event.set()
            await timer_task
