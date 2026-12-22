"""Curated contrast pairs. Scores here are only for constructing a pilot."""
import json
from .phonetics import readings

PAIRS = [
    ("同音异调","请在截止日期前提交申请。","截止","截至"),
    ("完全同音","法律保障每个人的基本权利。","权利","权力"),
    ("完全同音","书桌上放着一只花瓶。","花瓶","花屏"),
    ("完全同音","请仔细阅读这份声明。","声明","声名"),
    ("同音异调","我去医院看病。","医院","议院"),
    ("同音异调","我们需要研究这个问题。","研究","烟酒"),
    ("同音异调","这座城市的历史很悠久。","历史","理事"),
    ("同音异调","老师正在教室里讲课。","教室","教师"),
    ("非同音对照","我去医院看病。","医院","桌椅"),
    ("非同音对照","我们需要研究这个问题。","研究","火车"),
    ("非同音对照","请仔细阅读这份声明。","声明","雨伞"),
    ("非同音对照","书桌上放着一只花瓶。","花瓶","面包"),
]


def pairs():
    for k,(kind,text,src,dst) in enumerate(PAIRS):
        assert len(src)==len(dst) and text.count(src)==1
        noise = text.replace(src,dst)
        pos = text.index(src)
        a,b = [readings(s)[pos:pos+len(src)] for s in (text,noise)]
        assert all(a+b)
        same = [v[:2] for v in a]==[v[:2] for v in b]
        actual = "完全同音" if a==b else "同音异调" if same else "非同音对照"
        if kind!=actual:
            raise ValueError((src,dst,a,b))
        yield dict(id=k,category=kind,clean=text,noisy=noise,start=pos,end=pos+len(src))


if __name__=="__main__":
    for row in pairs():
        print(json.dumps(row,ensure_ascii=False))


