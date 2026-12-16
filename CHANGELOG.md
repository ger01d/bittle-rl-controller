# Changelog

## 1.1.0 — 2026-12-16

* **Crawling:** the L2 trigger lowers the body by up to 2 cm, continuously, while walking, turning or
  standing. New released policy `pretrained/bittle_crawl`, compiled into both firmwares.
* New config `configs/bittle_crawl.yaml` and the settings `command.drop_max_cm`, `p_drop_zero`,
  `p_drop_full`, `drop_resample_s`.
* `evaluate.py --drop`, `--side`; `export.py --cmd-vx-low`; `tools/robot.py run --drop`;
  `tools/ckpt_scan.py` commands with a drop.
* The shipped firmware takes policies with 40 inputs. Policies without body height (39 inputs,
  e.g. `bittle_walk`) need their own header, see `docs/developer.md`.

## 1.0.0 — 2026-12-13

* First release: forward, backward and curves with the DualShock (`pretrained/bittle_walk`).
