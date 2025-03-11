

def deep_connect(*dictionaries: dict):
    keyset = set(dictionaries[0].keys())
    allkey = (set(d) for d in dictionaries)
    # 全ての同じキー
    intersections = keyset.intersection(*allkey)
    # 中身が全て辞書であるキーを取り出す
    common_dict = (
        key
        for key in intersections
        if all(
            isinstance(d[key], dict)
            for d in dictionaries
            )
    )
    # 補正用の辞書を作成
    correction = {
        key: deep_connect(
            *(dictionary[key]
            for dictionary in dictionaries)
        )
        for key in common_dict
    }
    # 辞書の結合
    connected = {}
    for d in dictionaries: \
        connected = {**connected, **d}

    return {**connected, **correction}.copy()


def replace_value(obj, valuename: str, value):
    # obj must be dict or list
    # TODO this is not work if list and dict are mixed.
     
    if isinstance(obj, dict):
        return replace_value_d(obj, valuename, value)
    elif isinstance(obj, list):
        return replace_value_l(obj, valuename, value)
    else :
        raise NotImplementedError    


def replace_value_d(dictionary: dict, valuename: str, value):
    
    assert isinstance(dictionary, dict)

    # 深くまで探索
    replaced_dict = {
        k: replace_value_d(v, valuename, value) if isinstance(v, dict) else v
        for k, v in dictionary.items()
    }

    # この層において、代入した辞書を作成
    replaced_dict = {
        k: value if v == valuename else v
        for k, v in replaced_dict.items()
    }

    return replaced_dict

def replace_value_l(lst: dict, valuename: str, value):
    
    assert isinstance(lst, list)

    # 深くまで探索
    replaced_dict = [
        replace_value_l(v, valuename, value) if isinstance(v, list) else v
        for v in lst
    ]

    # 代入したリストを作成
    replaced_dict = [
        value if v == valuename else v
        for v in replaced_dict
    ]

    return replaced_dict

def replace_values(dict: dict, replace_dict: dict):
    do = dict
    for key, value in replace_dict.items():
        do = replace_value(do, key, value)
    return do

#TODO
def show_nested_dict(dictionary:dict):
    import yaml
    print(yaml.dump(dictionary))