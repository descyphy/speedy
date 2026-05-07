import numpy as np


class HistoryBuffer(object):
    def __init__(self, des_size, meas_size):
        self.des_size = int(des_size)
        self.meas_size = int(meas_size)

        # Initialize buffers as empty lists for efficient appending and easier management of different shapes
        self.epi_buf = []
        self.iter_buf = []
        self.sim_buf = []
        self.des_buf = []
        self.meas_buf = []
        self.rew_buf = []
        return

    def add(self, epi, iter, sim, des, meas, rew):
        # Validation
        assert len(des) == self.des_size
        assert len(meas) == self.meas_size

        # Append to lists
        self.epi_buf.append(epi)
        self.iter_buf.append(iter)
        self.sim_buf.append(sim)
        self.des_buf.append(des)
        self.meas_buf.append(meas)
        self.rew_buf.append(rew)
        return

    @property
    def size(self):
        return len(self.epi_buf)

    @property
    def is_empty(self):
        return self.size == 0

    def save(self, file_str): # .npz
        if self.is_empty:
            print( "HistoryBuffer: Warning! No data are collect. Nothing saved.")
            return
        np.savez_compressed(f"{file_str}",
            des_size  = self.des_size,
            meas_size = self.meas_size,
            epi_buf   = np.array(self.epi_buf),
            iter_buf  = np.array(self.iter_buf),
            sim_buf   = np.array(self.sim_buf),
            des_buf   = np.vstack(self.des_buf),
            meas_buf  = np.vstack(self.meas_buf),
            rew_buf   = np.array(self.rew_buf),
        )
        print(f"HistoryBuffer: Saved {self.size} samples to '{file_str}'")
        return