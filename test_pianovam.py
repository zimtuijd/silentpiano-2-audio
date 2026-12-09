import argparse
from pathlib import Path
from pprint import pprint

import numpy as np
from pyhocon import ConfigFactory
from scipy.io.wavfile import write as write_wav
import torch
from tqdm import tqdm

from core import utils
from core.dataloaders import DataLoaderFactory
from core.dataloaders.youtube_dataset import YoutubeDataset
from core.models import ModelFactory
from core.models.music_transformer_dev.music_transformer import MusicTransformer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def format_mm_ss(seconds: float) -> str:
    sec_int = max(0, int(seconds))
    return f"{sec_int // 60:02d}:{sec_int % 60:02d}"


def save_pm_as_wav(pm, wav_path: Path, sample_rate: int = 22050) -> None:
    audio = pm.synthesize(fs=sample_rate)
    if audio.size == 0:
        audio = np.zeros(sample_rate, dtype=np.float32)
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak * 0.9
    audio_int16 = (audio * 32767.0).astype(np.int16)
    write_wav(str(wav_path), sample_rate, audio_int16)


def main(args):
    torch.set_grad_enabled(False)

    checkpoint_path = Path(args.checkpoint)
    output_dir = Path(args.output)

    control_tensor = None
    if args.control is not None:
        control_tensor = utils.midi.pitch_histogram_string_to_control_tensor(args.control).to(DEVICE)

    cp = torch.load(checkpoint_path, map_location=DEVICE)
    cfg_path = Path(args.config)
    cfg = ConfigFactory.parse_file(str(cfg_path))
    instrument = cfg.get_string("dataset.instrument", args.instrument)
    pprint(cfg)
    print("Using Instrument:", instrument)

    model: MusicTransformer = ModelFactory(cfg).build(device=DEVICE)
    model.load_state_dict(cp["state_dict"])
    model.eval()

    dl = DataLoaderFactory(cfg).build(split=args.split)
    ds: YoutubeDataset = dl.dataset
    pprint(ds.samples[:5])

    clip_duration = cfg.get_float("dataset.duration")
    (output_dir / "midi").mkdir(parents=True, exist_ok=True)
    (output_dir / "audio").mkdir(parents=True, exist_ok=True)

    for data in tqdm(ds):
        index = data["index"]
        pose = data["pose"].to(DEVICE, non_blocking=True)
        sample = ds.samples[index]

        vid = getattr(sample, "vid", None) or sample.row.get("vid") or f"sample_{index:04d}"
        start_time = float(getattr(sample, "start_time", 0.0) or 0.0)

        print("pose shape before unsqueeze:", pose.shape)

        events = model.generate(
            pose.unsqueeze(0),
            target_seq_length=ds.num_events,
            beam=5,
            pad_idx=ds.PAD_IDX,
            sos_idx=ds.SOS_IDX,
            eos_idx=ds.EOS_IDX,
            control=control_tensor,
        )
        if events.shape[1] <= 0:
            print("=" * 100)
            print("No events generated for:", vid, sample)
            print("=" * 100)
            continue

        ss = format_mm_ss(start_time)
        ee = format_mm_ss(start_time + clip_duration)
        suffix = f"-{ss}-{ee}"

        sample_midi_dir = output_dir / "midi" / vid
        sample_audio_dir = output_dir / "audio" / vid
        sample_midi_dir.mkdir(parents=True, exist_ok=True)
        sample_audio_dir.mkdir(parents=True, exist_ok=True)

        midi_path = sample_midi_dir / f"{vid}{suffix}.mid"
        audio_path = sample_audio_dir / f"{vid}{suffix}.wav"

        pm = utils.midi.tensor_to_pm(events.squeeze(), instrument=instrument)
        pm.write(str(midi_path))
        save_pm_as_wav(pm, audio_path, sample_rate=22050)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("-o", "--output", required=True)
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("-s", "--split", default="val")
    parser.add_argument("-i", "--instrument", default="Acoustic Grand Piano")
    parser.add_argument("-cn", "--control", default=None)
    args = parser.parse_args()
    main(args)