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


def show_label_preview(default_directory):
    import ipywidgets as w
    from IPython.display import display

    directory = w.Text(value=str(default_directory), description='目前目錄')
    browse = w.Button(description='瀏覽路徑')
    folders = w.Dropdown(description='資料夾')
    enter = w.Button(description='進入選取目錄')
    load = w.Button(description='載入目前目錄', button_style='success')
    split = w.Dropdown(description='資料分組')
    photos = w.Dropdown(description='照片')
    previous, following = w.Button(description='上一張'), w.Button(description='下一張')
    position = w.Label()
    status = w.Label()
    preview = w.Image(format='jpeg', layout=w.Layout(max_width='100%', height='auto'))
    groups = {}

    def open_directory(path):
        children = sorted(p for p in path.iterdir() if p.is_dir() and not p.name.startswith('.'))
        directory.value = str(path)
        folders.options = [('..（上一層）', path.parent)] + [(p.name, p) for p in children]
        folders.index = None

    def navigate(button):
        try:
            target = folders.value if button is enter else Path(directory.value).expanduser()
            if target is not None:
                open_directory(target.resolve())
        except OSError as exc:
            status.value = str(exc)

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

    def load_directory(_):
        groups.clear()
        split.options = []
        select_split()
        try:
            root = Path(directory.value).expanduser().resolve()
            open_directory(root)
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
            if not groups:
                status.value = '這個目錄沒有可預覽的圖片。請選資料集根目錄或 LabelImg 輸出目錄。'
        except (OSError, ValueError) as exc:
            status.value = str(exc)

    browse.on_click(navigate)
    enter.on_click(navigate)
    load.on_click(load_directory)
    previous.on_click(lambda _: setattr(photos, 'index', photos.index-1))
    following.on_click(lambda _: setattr(photos, 'index', photos.index+1))
    split.observe(select_split, names='value')
    photos.observe(show_photo, names='index')
    open_directory(Path(default_directory))
    show_photo()
    display(w.VBox([w.HBox([directory, browse]), w.HBox([folders, enter, load]),
                    w.HBox([split, photos]), w.HBox([previous, following, position]), status, preview]))
