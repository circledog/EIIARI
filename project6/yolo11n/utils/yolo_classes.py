"""Road-sign classes and defaults shared by detection and control."""

CLASSES_LIST = ['stop', 'pedestrian', 'rail', 'blocked']
CONTROL_CLASS_MAP = (0, 2, 1, 3)
SIGN_SIZE_THRESHOLD = 50.0  # At a reference width of 416 px.


def get_cls_dict(category_num=4, class_map=None):
    """Match displayed labels to the IDs returned by the detector."""
    if category_num < 1:
        raise ValueError('category_num must be positive')
    names = CLASSES_LIST if category_num == 4 else [
        'CLS%d' % i for i in range(category_num)]
    mapping = list(range(category_num)) if class_map is None else list(class_map)
    if sorted(mapping) != list(range(category_num)):
        raise ValueError('class_map must be a permutation of class IDs')
    return {int(mapping[i]): name for i, name in enumerate(names)}
