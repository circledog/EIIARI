"""Read-only YOLO bounding-box preview for the Project 6 notebook."""

from io import BytesIO
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

if __package__:
    from .prepare_dataset import CLASSES, IMAGE_SUFFIXES
else:
    from prepare_dataset import CLASSES, IMAGE_SUFFIXES


def render_label_preview(image_path, label_path, names=CLASSES):
    with Image.open(image_path) as original:
        image = original.convert('RGB')
    image.thumbnail((1000, 720))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    colors = ('#ff6464', '#8effa2', '#7bdfff', '#ffe66b')
    if not label_path.is_file():
        return image, '缺少標註檔：' + label_path.name

    count = 0
    invalid = []
    for number, line in enumerate(label_path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        try:
            cls, x, y, w, h = map(float, line.split())
            if not (all(math.isfinite(v) for v in (cls, x, y, w, h))
                    and cls.is_integer() and 0 <= cls < len(names)
                    and 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise ValueError
        except ValueError:
            invalid.append(str(number))
            continue
        width, height = image.width - 1, image.height - 1
        left, right = max(0, x-w/2)*width, min(1, x+w/2)*width
        top, bottom = max(0, y-h/2)*height, min(1, y+h/2)*height
        index = int(cls)
        color = colors[index % len(colors)]
        draw.rectangle((round(left), round(top), round(right), round(bottom)), outline=color, width=2)
        draw.text((left, max(0, top-13)), names[index], fill=color, font=font,
                  stroke_width=2, stroke_fill='black')
        count += 1
    status = '{} 個標註框'.format(count)
    if invalid:
        status += '。格式錯誤，已略過第 {} 行。'.format('、'.join(invalid))
    return image, status


def find_preview_datasets(directory, depth=2):
    """Find dataset roots and flat photo folders near the notebook."""
    try:
        entries = sorted(directory.iterdir())
    except OSError:
        return []
    if (directory / 'images').is_dir() or any(
        path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES for path in entries
    ):
        return [directory]
    if depth == 0:
        return []
    ignored = {'runs', '__pycache__', 'node_modules', 'venv'}
    return [
        dataset for folder in entries
        if folder.is_dir() and folder.name not in ignored and not folder.name.startswith('.')
        for dataset in find_preview_datasets(folder, depth - 1)
    ]


def show_label_preview(default_directory):
    import ipywidgets as w
    from IPython.display import display

    base = Path(default_directory).resolve()
    dataset = w.Dropdown(description='資料集', layout=w.Layout(width='min(100%, 520px)'))
    refresh = w.Button(description='重新掃描', icon='refresh')
    directory = w.Text(description='資料夾路徑', placeholder='輸入伺服器上資料集的完整路徑',
                       layout=w.Layout(width='min(100%, 520px)'))
    custom_load = w.Button(description='載入')
    custom = w.Accordion(children=[w.HBox([directory, custom_load])], selected_index=None)
    custom.set_title(0, '資料集在其他位置')
    loaded = w.Label()
    split = w.Dropdown(description='資料分組')
    photos = w.Dropdown(description='照片')
    previous, following = w.Button(description='上一張'), w.Button(description='下一張')
    position = w.Label()
    status = w.Label()
    preview = w.Image(format='jpeg', layout=w.Layout(max_width='100%', height='auto'))
    groups = {}

    def show_photo(_=None):
        preview.value = b''
        index = photos.index
        previous.disabled = index is None or index == 0
        following.disabled = index is None or index >= len(photos.options)-1
        position.value = '' if index is None else '{}/{}'.format(index+1, len(photos.options))
        if photos.value is not None:
            image, label, names = photos.value
            try:
                frame, message = render_label_preview(image, label, names)
                data = BytesIO()
                frame.save(data, format='JPEG', quality=90)
                preview.value = data.getvalue()
                status.value = message
            except (OSError, ValueError) as exc:
                status.value = str(exc)

    def select_split(_=None):
        photos.options = groups.get(split.value, [])
        photos.index = 0 if photos.options else None
        show_photo()

    def load_directory(root):
        groups.clear()
        loaded.value = ''
        status.value = ''
        split.options = []
        select_split()
        try:
            classes_file = root / 'classes.txt'
            names = (tuple(line.strip() for line in classes_file.read_text(encoding='utf-8-sig').splitlines()
                           if line.strip()) if classes_file.is_file() else CLASSES)
            images = root / 'images'
            if images.is_dir():
                available = [(key, images / key, root / 'labels' / key)
                             for key in ('train', 'val', 'test') if (images / key).is_dir()]
                if not available:
                    available = [('全部', images, root / 'labels')]
            else:
                available = [('全部', root, root)]
            for key, image_dir, label_dir in available:
                options = []
                paths = image_dir.iterdir() if image_dir == root else image_dir.rglob('*')
                for path in sorted(paths):
                    if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                        relative = path.relative_to(image_dir)
                        options.append((relative.as_posix(),
                                        (path, (label_dir / relative).with_suffix('.txt'), names)))
                if options:
                    groups[key] = options
            split.options = list(groups)
            split.index = 0 if groups else None
            select_split()
            if groups:
                loaded.value = str(root)
            else:
                status.value = '這個目錄沒有可預覽的圖片。請選資料集根目錄或 LabelImg 輸出目錄。'
        except (OSError, ValueError) as exc:
            status.value = str(exc)

    def select_dataset(change):
        if change['new'] is None:
            groups.clear()
            split.options = []
            select_split()
            loaded.value = ''
            status.value = '請從上方選擇資料集。'
        else:
            load_directory(change['new'])

    def scan_datasets(_=None):
        previous_dataset = dataset.value
        candidates = find_preview_datasets(base)
        if previous_dataset and previous_dataset.is_dir() and previous_dataset not in candidates:
            candidates.append(previous_dataset)
        dataset.options = [('請選擇資料集', None)] + [
            (base.name if path == base else str(path.relative_to(base)) if base in path.parents
             else str(path), path)
            for path in candidates
        ]
        preferred = base / 'project6_車道標示'
        selected = (previous_dataset if previous_dataset in candidates else
                    preferred if preferred in candidates else
                    candidates[0] if len(candidates) == 1 else None)
        if selected is not None and selected == dataset.value:
            load_directory(selected)
        else:
            dataset.value = selected
        if not candidates and not loaded.value:
            status.value = '找不到可預覽的資料集。請解壓到 project6/ 後重新掃描，或展開「資料集在其他位置」。'

    def load_custom(_):
        if not directory.value.strip():
            status.value = '請輸入資料夾路徑。'
            return
        path = Path(directory.value.strip()).expanduser()
        target = (base / path).resolve()
        if not target.is_dir():
            status.value = '找不到資料夾：' + str(target)
            return
        if target not in [value for _, value in dataset.options]:
            dataset.options = (*dataset.options, (str(target), target))
        if dataset.value == target:
            load_directory(target)
        else:
            dataset.value = target
        custom.selected_index = None

    refresh.on_click(scan_datasets)
    custom_load.on_click(load_custom)
    previous.on_click(lambda _: setattr(photos, 'index', photos.index-1))
    following.on_click(lambda _: setattr(photos, 'index', photos.index+1))
    split.observe(select_split, names='value')
    photos.observe(show_photo, names='index')
    dataset.observe(select_dataset, names='value')
    show_photo()
    scan_datasets()
    display(w.VBox([w.HBox([dataset, refresh]), custom, loaded, w.HBox([split, photos]),
                    w.HBox([previous, following, position]), status, preview]))
