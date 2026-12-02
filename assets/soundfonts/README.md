# SoundFonts for MIDI → WAV listening

| File | Source | Notes |
|------|--------|-------|
| `gnusmas_gm_soundfont_2.00.sf2` | [kli2013/gnusmas-soundfonts](https://github.com/kli2013/gnusmas-soundfonts) (v2.00) | GM bank; **program 107 = Zheng (筝)** |
| `Zheng.sf2` | symlink → above | Convenience path for `--sf2` |

## Usage

```bash
python scripts/export_midi.py \
  --run runs/guzheng/2026-07-05_baseline \
  --checkpoint runs/guzheng/2026-07-05_baseline/best_e_1665 \
  --synthesize \
  --sf2 assets/soundfonts/Zheng.sf2 \
  --program 107 \
  --track-ids 102,31,86
```

License: follow the upstream Gnusmas README in the GitHub repo.
