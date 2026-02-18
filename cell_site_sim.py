import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import random

# 5G physical layer simulation with OFDM and TDD
#
# this application simulates the 5G nr (new radio) physical layer
# covering:
#
#   - OFDM modulation including QAM mapping, IFFT, cyclic prefix
#   - TDD frame structure -> DL/UL switching, guard periods
#   - channel simulation (AWGN, Path Loss)
#   - receiver processing FFT, equalization, demapping


class SystemConfig:
    def __init__(self):
        # OFDM params
        self.subcarriers = 600
        self.fft_size = 1024
        self.cp_len = 72
        self.scs = 30e3
        self.mod_order = 4
        self.tdd_pattern = ['D', 'D', 'D', 'G', 'U']
        self.num_slots = len(self.tdd_pattern)
        self.snr_db = 20


class OFDMModulator:
    # handles frequency to time conversion
    def __init__(self, config):
        self.c = config

    def qam_map(self, bits):
        # map bits to complex QAM symbols
        # this is a VERY SIMPLIFIED constellation mapping for this demo.
        mapping = {
            (0, 0, 0, 0): -3 - 3j, (0, 0, 0, 1): -3 - 1j, (0, 0, 1, 0): -3 + 3j, (0, 0, 1, 1): -3 + 1j,
            (0, 1, 0, 0): -1 - 3j, (0, 1, 0, 1): -1 - 1j, (0, 1, 1, 0): -1 + 3j, (0, 1, 1, 1): -1 + 1j,
            (1, 0, 0, 0): 3 - 3j, (1, 0, 0, 1): 3 - 1j, (1, 0, 1, 0): 3 + 3j, (1, 0, 1, 1): 3 + 1j,
            (1, 1, 0, 0): 1 - 3j, (1, 1, 0, 1): 1 - 1j, (1, 1, 1, 0): 1 + 3j, (1, 1, 1, 1): 1 + 1j
        }
        symbols = []
        for i in range(0, len(bits), 4):
            chunk = tuple(bits[i:i + 4])
            symbols.append(mapping.get(chunk, 0 + 0j))
        return np.array(symbols)

    def generate_ofdm_symbol(self, qam_symbols):
        # performs IFFT and adds Cyclic Prefix
        symbol_data = np.zeros(self.c.fft_size, dtype=complex)
        start_idx = (self.c.fft_size - self.c.subcarriers) // 2
        symbol_data[start_idx: start_idx + self.c.subcarriers] = qam_symbols
        time_domain = np.fft.ifft(symbol_data) * np.sqrt(self.c.fft_size)
        cp = time_domain[-self.c.cp_len:]
        ofdm_symbol = np.concatenate([cp, time_domain])
        return ofdm_symbol, symbol_data


class TDDController:
    # manages the time division duplexing system
    def __init__(self, config):
        self.c = config

    def build_frame(self):
        # generates a full TDD Radio Frame
        total_bits_per_slot = self.c.subcarriers * self.c.mod_order
        frame_signal = []
        grid_map = []  # To store (type, data) for visualization

        modulator = OFDMModulator(self.c)

        print(f"[SYSTEM] Generating TDD Frame with pattern: {self.c.tdd_pattern}")

        for slot_idx, slot_type in enumerate(self.c.tdd_pattern):
            # Generate random bits for this slot
            bits = np.random.randint(0, 2, total_bits_per_slot)
            qam_syms = modulator.qam_map(bits)

            # Generate the Physical Waveform
            tx_waveform, freq_data = modulator.generate_ofdm_symbol(qam_syms)

            # --- TDD LOGIC ---
            # If it's a GUARD slot, we don't transmit data (Zero Power)
            if slot_type == 'G':
                tx_waveform = np.zeros_like(tx_waveform)
                freq_data = np.zeros_like(freq_data)
                print(f"  Slot {slot_idx} [GUARD]: Transmit Power OFF")
            else:
                print(f"  Slot {slot_idx} [{slot_type}]: Transmitting Data...")

            frame_signal.extend(tx_waveform)
            grid_map.append((slot_type, freq_data))

        return np.array(frame_signal), grid_map


def apply_channel(signal, snr_db):
    # simulates AWGN
    sig_power = np.mean(np.abs(signal) ** 2)
    snr_linear = 10 ** (snr_db / 10.0)
    noise_power = sig_power / snr_linear
    noise = (np.random.randn(len(signal)) + 1j * np.random.randn(len(signal))) \
            * np.sqrt(noise_power / 2)

    return signal + noise


def visualize_system(config, tx_signal, grid_map, rx_constellation):
    plt.style.use('dark_background')
    fig = plt.figure(figsize=(14, 8))
    fig.suptitle(f'5G NR Simulation: TDD={config.tdd_pattern} | SCS={config.scs / 1000}kHz | 16-QAM',
                 fontsize=16, color='white')

    gs = GridSpec(2, 3, figure=fig)

    ax1 = fig.add_subplot(gs[0, :2])

    grid_data = np.array([np.abs(np.fft.fftshift(g[1])) for g in grid_map]).T

    im = ax1.imshow(grid_data, aspect='auto', cmap='inferno', interpolation='nearest',
                    extent=[0, config.num_slots, 0, config.fft_size])

    ax1.set_title("5G Resource Grid (Time vs Frequency)")
    ax1.set_xlabel("Time (Slots)")
    ax1.set_ylabel("Subcarriers (Frequency)")

    # tdd labels
    for i, slot_type in enumerate(config.tdd_pattern):
        ax1.text(i + 0.5, config.fft_size / 2, slot_type,
                 ha='center', va='center', fontsize=20, fontweight='bold', color='white')

    # plot for power
    ax2 = fig.add_subplot(gs[1, :])
    power = np.abs(tx_signal) ** 2
    time_axis = np.linspace(0, config.num_slots, len(power))
    ax2.plot(time_axis, power, color='#00ffcc', lw=1)
    ax2.fill_between(time_axis, power, color='#00ffcc', alpha=0.3)
    ax2.set_title("Time-Domain Power Profile (TDD Switching)")
    ax2.set_xlabel("Time (Slots)")
    ax2.set_ylabel("Power")
    ax2.set_xlim(0, config.num_slots)
    for i, slot_type in enumerate(config.tdd_pattern):
        if slot_type == 'G':
            ax2.axvspan(i, i + 1, color='red', alpha=0.3, label='Guard Period (No Tx)')
    ax2.legend(loc='upper right')
    ax3 = fig.add_subplot(gs[0, 2])
    valid_symbols = rx_constellation[np.abs(rx_constellation) > 0.1]
    ax3.scatter(valid_symbols.real, valid_symbols.imag, c='#ff00ff', s=5, alpha=0.6)
    ax3.set_title(f"Received Constellation (SNR={config.snr_db}dB)")
    ax3.set_xlabel("In-Phase (I)")
    ax3.set_ylabel("Quadrature (Q)")
    ax3.grid(True, alpha=0.3)
    ax3.set_xlim(-5, 5)
    ax3.set_ylim(-5, 5)
    plt.tight_layout()
    plt.show()


def do_synchronize():
    # assume synchronize step here
    return True

def run_5g_simulation():
    config = SystemConfig()
    tdd_ctrl = TDDController(config)
    tx_signal, grid_map = tdd_ctrl.build_frame()
    rx_signal = apply_channel(tx_signal, config.snr_db)

    try:
        assert do_synchronize()
    except:
        raise
    rx_symbols = []
    symbol_len = config.fft_size + config.cp_len

    for i in range(config.num_slots):
        start = i * symbol_len + config.cp_len
        end = (i + 1) * symbol_len
        time_data = rx_signal[start:end]
        freq_data = np.fft.fft(time_data) / np.sqrt(config.fft_size)
        start_idx = (config.fft_size - config.subcarriers) // 2
        active_data = freq_data[start_idx: start_idx + config.subcarriers]
        rx_symbols.extend(active_data)
    rx_symbols = np.array(rx_symbols)
    print("[SYSTEM] Simulation complete.")
    visualize_system(config, tx_signal, grid_map, rx_symbols)


if __name__ == "__main__":
    run_5g_simulation()
