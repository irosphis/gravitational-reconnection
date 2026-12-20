"""Fonts for the English and optional Chinese figures."""
from pathlib import Path
from matplotlib import font_manager

STATIC_FONT_CANDIDATES = [
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
    '/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf',
    str(Path.home() / '.nix-profile/share/texmf/fonts/opentype/public/fandol/FandolSong-Regular.otf'),
    str(Path.home() / '.nix-profile/share/texmf/fonts/opentype/public/fandol/FandolHei-Regular.otf'),
]
for fp in STATIC_FONT_CANDIDATES:
    if Path(fp).exists():
        font_manager.fontManager.addfont(fp)

static_families = {
    f.name for f in font_manager.fontManager.ttflist
    if not f.fname.endswith('-VF.otf.ttc')
}
preferred_zh_font = 'DejaVu Serif'
for cand in ['FandolSong', 'Noto Serif CJK SC', 'Noto Sans CJK SC', 'Noto Sans CJK JP', 'FandolHei', 'SimSun', 'Microsoft YaHei']:
    if cand in static_families:
        preferred_zh_font = cand
        break

preferred_en_font = 'DejaVu Serif'
for cand in ['Liberation Serif', 'Times New Roman', 'STIXGeneral', 'DejaVu Serif']:
    if cand in static_families:
        preferred_en_font = cand
        break
