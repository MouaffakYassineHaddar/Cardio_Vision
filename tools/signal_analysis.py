import numpy as np


def extract_basic_features(signal_data: dict) -> dict:
    '''
    Extrait des features simples depuis un signal ECG.
    On analyse par défaut Lead II si disponible.
    '''

    signal = signal_data["signal"]
    fs = signal_data["fs"]
    leads = signal_data["leads"]

    lead_idx = 1 if signal.shape[1] > 1 else 0
    lead = signal[:, lead_idx]

    features = {
        "record_id": signal_data.get("ecg_id", "unknown"),
        "fs": fs,
        "n_samples": signal.shape[0],
        "n_leads": signal.shape[1],
        "duration_s": round(signal.shape[0] / fs, 2),
        "lead_analyzed": leads[lead_idx] if leads else "Lead_II",
        "amplitude_min_mV": round(float(np.min(lead)), 4),
        "amplitude_max_mV": round(float(np.max(lead)), 4),
        "amplitude_range_mV": round(float(np.max(lead) - np.min(lead)), 4),
    }

    try:
        import neurokit2 as nk

        clean = nk.ecg_clean(lead, sampling_rate=fs)
        _, rpeaks = nk.ecg_peaks(clean, sampling_rate=fs)
        peaks = rpeaks["ECG_R_Peaks"]

        if len(peaks) > 1:
            rr_ms = np.diff(peaks) / fs * 1000
            rr_valid = rr_ms[(rr_ms >= 300) & (rr_ms <= 2000)]

            if len(rr_valid) > 0:
                features["mean_rr_ms"] = round(float(np.mean(rr_valid)), 2)
                features["hr_bpm"] = round(float(60000 / np.mean(rr_valid)), 2)
                features["sdnn_ms"] = round(float(np.std(rr_valid)), 2)
                features["r_peaks_count"] = int(len(peaks))
                features["detection_method"] = "neurokit2"
            else:
                features["detection_method"] = "neurokit2_no_valid_rr"
        else:
            features["detection_method"] = "neurokit2_insufficient_peaks"

    except Exception as e:
        features["detection_method"] = "failed"
        features["error"] = str(e)

    signal_power = np.var(lead)
    noise_estimate = np.var(np.diff(lead))
    features["snr_db"] = round(float(10 * np.log10(signal_power / (noise_estimate + 1e-10))), 2)

    return features
