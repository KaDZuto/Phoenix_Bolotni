#!/usr/bin/env python3
"""Build a dependency-free, editable PowerPoint deck for the coursework proposal."""

from __future__ import annotations

import html
import zipfile
from pathlib import Path


OUT = Path(__file__).resolve().parents[1] / "docs" / "Phoenix_Bolotni_coursework.pptx"
EMU = 914400
W, H = 13.333333, 7.5
NAVY = "102333"
PANEL = "1B3446"
TEAL = "46D6C1"
GOLD = "F3BD62"
WHITE = "F4F7F8"
MUTED = "B8C8D2"
RED = "FF887A"


def e(v: float) -> int:
    return round(v * EMU)


def esc(s: str) -> str:
    return html.escape(s, quote=False)


def shape_xml(sid: int, name: str, x: float, y: float, w: float, h: float,
              paragraphs: list[dict] | None = None, fill: str | None = None,
              line: str | None = None, radius: bool = False,
              margin: float = 0.14, valign: str = "ctr") -> str:
    geom = "roundRect" if radius else "rect"
    fill_xml = f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else "<a:noFill/>"
    line_xml = f'<a:ln w="12700"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill></a:ln>' if line else '<a:ln><a:noFill/></a:ln>'
    tx = ""
    if paragraphs is not None:
        plist = []
        for p in paragraphs:
            text = esc(p.get("text", ""))
            color = p.get("color", WHITE)
            size = int(p.get("size", 18) * 100)
            bold = ' b="1"' if p.get("bold") else ""
            font = esc(p.get("font", "Aptos"))
            bullet = '<a:buChar char="•"/>' if p.get("bullet") else "<a:buNone/>"
            lvl = int(p.get("level", 0))
            para_space = int(p.get("space_after", 8) * 100)
            plist.append(
                f'<a:p><a:pPr lvl="{lvl}" marL="{e(0.22) if p.get("bullet") else 0}" indent="{-e(0.16) if p.get("bullet") else 0}">'
                f'<a:lnSpc><a:spcPct val="108000"/></a:lnSpc><a:spcAft><a:spcPts val="{para_space}"/></a:spcAft>{bullet}</a:pPr>'
                f'<a:r><a:rPr lang="ru-RU" sz="{size}"{bold} dirty="0"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
                f'<a:latin typeface="{font}"/><a:ea typeface="{font}"/><a:cs typeface="{font}"/></a:rPr><a:t>{text}</a:t></a:r>'
                '<a:endParaRPr lang="ru-RU" sz="1800"/></a:p>'
            )
        tx = (
            f'<p:txBody><a:bodyPr wrap="square" anchor="{valign}" lIns="{e(margin)}" rIns="{e(margin)}" '
            f'tIns="{e(margin)}" bIns="{e(margin)}"><a:spAutoFit/></a:bodyPr><a:lstStyle/>{"".join(plist)}</p:txBody>'
        )
    return (
        f'<p:sp><p:nvSpPr><p:cNvPr id="{sid}" name="{esc(name)}"/><p:cNvSpPr txBox="{1 if paragraphs is not None else 0}"/>'
        f'<p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off x="{e(x)}" y="{e(y)}"/><a:ext cx="{e(w)}" cy="{e(h)}"/></a:xfrm>'
        f'<a:prstGeom prst="{geom}"><a:avLst/></a:prstGeom>{fill_xml}{line_xml}</p:spPr>{tx}</p:sp>'
    )


def slide_xml(shapes: list[str]) -> str:
    tree = (
        '<p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
        + "".join(shapes) + "</p:spTree>"
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        f'<p:cSld><p:bg><p:bgPr><a:solidFill><a:srgbClr val="{NAVY}"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>{tree}</p:cSld>'
        '<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>'
    )


def textbox(sid: int, x: float, y: float, w: float, h: float, text: str, size=18, color=WHITE, bold=False, valign="ctr") -> str:
    return shape_xml(sid, f"Text {sid}", x, y, w, h, [{"text": text, "size": size, "color": color, "bold": bold}], margin=0, valign=valign)


def card(sid: int, x: float, y: float, w: float, h: float, title: str, body: list[str], accent=TEAL, body_size=15) -> list[str]:
    out = [shape_xml(sid, f"Card {sid}", x, y, w, h, fill=PANEL, line="29495B", radius=True)]
    paras = [{"text": title, "size": 19, "bold": True, "color": accent, "space_after": 13}]
    paras += [{"text": s, "size": body_size, "color": WHITE, "bullet": True, "space_after": 9} for s in body]
    out.append(shape_xml(sid + 1, f"Card text {sid}", x + .10, y + .08, w - .20, h - .16, paras, margin=.17, valign="ctr"))
    return out


def header(sid: int, title: str, subtitle: str | None = None) -> list[str]:
    out = [textbox(sid, .62, .35, 12.1, .48, title, 27, WHITE, True)]
    if subtitle:
        out.append(textbox(sid + 1, .65, .88, 12.0, .38, subtitle, 12, MUTED))
    out.append(shape_xml(sid + 2, "Header rule", .65, 1.34, 12.0, .025, fill=TEAL))
    return out


def footer(sid: int, n: int) -> list[str]:
    return [textbox(sid, .65, 7.12, 8.8, .22, "PHOENIX BOLOTNI  •  курсовой проект  •  проектное предложение", 9, MUTED),
            textbox(sid + 1, 12.1, 7.08, .55, .26, f"{n:02d}", 10, TEAL, True)]


slides: list[str] = []

# 1 — cover
s = [shape_xml(2, "Accent block", 9.0, 0, 4.34, 7.5, fill=PANEL)]
s += [shape_xml(3, "Accent bar", .78, 1.02, .10, 1.10, fill=TEAL)]
s += [textbox(4, 1.12, .92, 7.4, .48, "КУРСОВОЙ ПРОЕКТ  /  БИОАКУСТИКА", 12, TEAL, True)]
s += [textbox(5, 1.05, 1.78, 7.5, 1.55, "Птицы по звуку", 38, WHITE, True)]
s += [textbox(6, 1.1, 3.25, 7.25, 1.18, "Обнаружение событий, классификация видов\nи экспертная проверка полевых записей", 21, MUTED)]
s += [textbox(7, 1.1, 5.62, 7.1, .45, "Phoenix Bolotni", 19, GOLD, True)]
s += [textbox(8, 9.55, 1.0, 3.1, .55, "ЗВУК", 13, MUTED, True)]
s += [textbox(9, 9.52, 1.65, 3.25, .75, "≈ ≋  ♫  ≋ ≈", 28, TEAL, True)]
s += [textbox(10, 9.55, 3.02, 3.15, .45, "МОДЕЛЬ", 13, MUTED, True)]
s += [textbox(11, 9.5, 3.62, 3.35, .78, "птица?\nкакой вид?", 23, WHITE, True)]
s += [textbox(12, 9.55, 5.18, 3.15, .42, "ЧЕЛОВЕК", 13, MUTED, True)]
s += [textbox(13, 9.5, 5.78, 3.3, .8, "проверяет\nи уточняет", 21, GOLD, True)]
s += footer(14, 1)
slides.append(slide_xml(s))

# 2 problem
s = header(2, "Проблема: поле звучит сложнее, чем датасет", "Нужно уменьшать ложные тревоги, не обещая невозможного")
s += card(10, .72, 1.72, 3.85, 3.85, "СРЕДА", ["Ветер, дождь, транспорт, насекомые", "Несколько голосов звучат одновременно", "Микрофоны и расстояния отличаются"], TEAL, 15)
s += card(20, 4.75, 1.72, 3.85, 3.85, "ДАННЫЕ", ["Мало независимых записей", "Нарезки одной записи похожи друг на друга", "Архивные записи ≠ полевые условия"], GOLD, 15)
s += card(30, 8.78, 1.72, 3.85, 3.85, "ОШИБКА", ["Закрытый список вынуждает выбрать вид", "Высокий softmax не равен достоверности", "Ложное обнаружение портит карту"], RED, 15)
s += textbox(45, 1.0, 5.90, 11.35, .65, "Правильный ответ иногда — «не знаю, отправить на проверку».", 21, WHITE, True)
s += footer(46, 2); slides.append(slide_xml(s))

# 3 existing work and caveat
s = header(3, "Первый полный прогон: результат честный, но слабый", "81 независимая запись test; метрики из docs/HF_TRAINING_REPORT.md")
s += card(10, .78, 1.72, 5.75, 4.50, "ЧТО ИЗМЕРЕНО", ["Записи: macro-F1 0.200, accuracy 0.531", "Detection: precision 0.611, recall 0.367", "Окна: macro-F1 0.231", "ONNX совпадает с PyTorch (3.7e-05)"], TEAL, 15)
s += card(30, 6.8, 1.72, 5.75, 4.50, "ЧЕГО НЕ ДОКАЗАНО", ["8 из 10 видов: F1 = 0", "Отказов нет: reject-порог = 0", "Метки не прослушаны орнитологом", "География РФ не подтверждена"], GOLD, 15)
s += textbox(50, 1.0, 6.38, 11.25, .40, "Это рабочий baseline и конвейер, а не готовая полевая модель.", 16, RED, True)
s += footer(51, 3); slides.append(slide_xml(s))

# 4 flow architecture
s = header(4, "Идея системы: модель предлагает, специалист подтверждает", "Замкнутый цикл улучшения данных вместо одноразового предсказания")
nodes = [("1", "ПОЛЕВОЙ\nЗВУК"), ("2", "ОКНО +\nLOG-MEL"), ("3", "СОБЫТИЕ?\nптица / фон"), ("4", "ВИД +\nИНТЕРВАЛ"), ("5", "ЭКСПЕРТ\nпроверяет")]
for i, (num, label) in enumerate(nodes):
    x = .68 + i * 2.55
    s += shape_xml(10+i*3, f"Node {i}", x, 2.18, 2.05, 1.42, fill=PANEL, line="31566A", radius=True)
    s += textbox(11+i*3, x+.08, 2.29, .38, .34, num, 16, TEAL, True)
    s += textbox(12+i*3, x+.12, 2.72, 1.82, .7, label, 16, WHITE, True)
    if i < 4:
        s += textbox(25+i, x+2.07, 2.55, .42, .55, "→", 24, GOLD, True)
s += card(10, 1.05, 4.28, 4.95, 1.72, "ЕСЛИ НЕУВЕРЕНА", ["Отказ / «другой звук»", "Очередь ручной проверки"], GOLD, 14)
s += card(30, 7.25, 4.28, 4.95, 1.72, "ПОСЛЕ ПРОВЕРКИ", ["Метка с происхождением", "Новая версия данных и модели"], TEAL, 14)
s += footer(50, 4); slides.append(slide_xml(s))

# 5 approaches
s = header(5, "Сравниваем две постановки — очистка звука только как эксперимент", "Сначала baseline, затем более сложный каскад на тех же сплитах")
s += card(10, .82, 1.78, 5.72, 3.82, "A · ПРЯМОЙ КЛАССИФИКАТОР", ["Виды + репрезентативный класс фона", "Порог отказа выбираем на validation", "Проще, быстрее и хороший baseline"], TEAL, 15)
s += card(30, 6.78, 1.78, 5.72, 3.82, "B · ДВУХСТУПЕНЧАТЫЙ КАСКАД", ["Детектор: есть птичье событие?", "Классификатор: какой целевой вид?", "Считаем также пропуски детектора"], GOLD, 15)
s += textbox(15, 1.0, 5.95, 11.3, .75, "Denoising не включаем автоматически: фильтр способен стереть тихий голос. Сравнить до/после и проверить ошибки.", 16, WHITE, True)
s += footer(16, 5); slides.append(slide_xml(s))

# 6 data
s = header(6, "Данные: лицензии важнее удобства скачивания", "Основной прогон строится на iNaturalist CC0 и FSD50K CC0/CC-BY")
s += card(10, .78, 1.7, 3.88, 4.45, "1 · ПТИЦЫ", ["iNaturalist CC0 через HF bird-sounds", "10 доступных видов из whitelist", "Атрибуция и URL в combined_attribution.csv"], TEAL, 14)
s += card(20, 4.75, 1.7, 3.88, 4.45, "2 · ФОН И НЕЦЕЛЕВЫЕ", ["FSD50K dev: дождь/ветер/транспорт/природа", "_noise — другие птицы вне списка", "NC / Sampling+ / ShareAlike исключены"], GOLD, 14)
s += card(30, 8.72, 1.7, 3.88, 4.45, "3 · YOUTUBE И ПИЛОТ", ["Доступность YouTube ≠ право переобучать", "ESC-50 только некоммерчески, CC BY-NC", "BiVA — одна украинская запись, не РФ"], RED, 14)
s += footer(45, 6); slides.append(slide_xml(s))

# 7 math
s = header(7, "Математика — от сигнала до решения", "Формулы описывают метод; качество всё равно устанавливает эксперимент")
s += card(10, .78, 1.66, 5.75, 4.75, "ПРЕДСТАВЛЕНИЕ СИГНАЛА", ["STFT: X(m,k)=Σ x[n+mH] w[n] e^(−i2πkn/N)", "Мощность: S(m,k)=|X(m,k)|²", "Log-Mel: L=log(BS+ε)", "pᵢ=eᶻⁱ / Σⱼeᶻʲ", "Loss=−(1/N)Σ log pᵧ(x)"], TEAL, 14)
s += card(30, 6.78, 1.66, 5.75, 4.75, "МЕТРИКИ И ОТКАЗ", ["F1꜀=2P꜀R꜀/(P꜀+R꜀)", "Macro-F1=(1/C)Σ F1꜀", "τ и q: macro-F1 + accuracy на validation", "k-NN: взвешенное голосование соседей в embedding", "Порог τ выбирается на validation, не test"], GOLD, 14)
s += footer(50, 7); slides.append(slide_xml(s))

# 8 evaluation/theorems
s = header(8, "Как проверить, что улучшение настоящее?", "Независимые записи важнее большого числа похожих нарезок")
s += card(10, .78, 1.72, 5.75, 4.45, "ЭКСПЕРИМЕНТ", ["Train / validation / test по исходным записям", "По возможности разделить место / дату / устройство", "Macro-F1, PR-AUC, confusion matrix", "Отказы, ложные тревоги в час, event recall", "Bootstrap по записям → доверительный интервал"], TEAL, 14)
s += card(30, 6.78, 1.72, 5.75, 4.45, "МАТЕМАТИЧЕСКАЯ ЧЕСТНОСТЬ", ["Универсальная аппроксимация ≠ обобщение", "Окна одной записи зависимы", "Хёффдинг нельзя применять к окнам как к независимым", "Архив → поле: domain shift", "Softmax score ≠ вероятность без калибровки"], GOLD, 14)
s += footer(50, 8); slides.append(slide_xml(s))

# 9 labeling
s = header(9, "Разметка на ходу: короткий путь для орнитолога", "Локальный Flutter-прототип собран: WAV → волновая форма → интервал → SQLite + outbox")
steps = [("ЗАПИСЬ", "Согласие + метаданные"), ("ВЫДЕЛИТЬ", "Начало / конец события"), ("ПРОСЛУШАТЬ", "Зациклить трудный фрагмент"), ("ПОДТВЕРДИТЬ", "Вид / не знаю / несколько"), ("ЭКСПОРТ", "Версия + происхождение")]
for i, (a,b) in enumerate(steps):
    y = 1.74 + i*.91
    s += shape_xml(10+i*2, f"Step {i}", .9, y, 3.0, .68, fill=PANEL, line="31566A", radius=True)
    s += textbox(11+i*2, 1.02, y+.06, 2.75, .54, a, 16, TEAL if i%2==0 else GOLD, True)
    s += textbox(25+i, 4.22, y+.06, 7.85, .54, "→  "+b, 17, WHITE)
s += textbox(40, 1.0, 6.45, 11.3, .36, "Неопределённая и непроверенная метка остаётся provisional — не становится обучающей истиной автоматически.", 13, MUTED, True)
s += footer(41, 9); slides.append(slide_xml(s))

# 10 roadmap
s = header(10, "План работы и проверяемые результаты", "Сначала закрыть данные и оценку, затем расширять функциональность")
stages = [
    ("01", "Аудит", "лицензии · группы · протокол"),
    ("02", "Пилот", "проверить классы и фон"),
    ("03", "Baseline", "независимый test · отчёт"),
    ("04", "Сравнение", "direct vs cascade"),
    ("05", "Демонстрация", "разметка · карта"),
]
for i,(num,title,desc) in enumerate(stages):
    x=.68+i*2.53
    s+=shape_xml(10+i*2,f"Milestone {num}",x,2.05,2.22,2.40,fill=PANEL,line="31566A",radius=True)
    s+=textbox(11+i*2,x+.15,2.22,1.88,.42,num,17,TEAL,True)
    s+=textbox(30+i,x+.12,2.78,1.98,.52,title,18,WHITE,True)
    s+=textbox(40+i,x+.12,3.38,1.98,.78,desc,12,MUTED)
    if i<4:s+=textbox(25+i,x+2.17,2.85,.34,.45,"→",20,GOLD,True)
s+=card(25,.9,4.95,11.55,1.35,"КРИТЕРИЙ ГОТОВНОСТИ",["Воспроизводимая оценка на независимых записях + показанный путь от экспертной разметки к обновлению модели."],TEAL,14)
s+=footer(50,10); slides.append(slide_xml(s))

# 11 — coursework topic and data storage
s = header(11, "Тема курсовой: данные, разметка и честная оценка", "Не «нейросеть вместо орнитолога», а управляемый конвейер наблюдений")
s += card(10, .78, 1.66, 3.88, 4.40, "ФОРМУЛИРОВКА", ["Сбор, разметка и хранение аудио", "Открытый класс и отказ от ответа", "Оценка на независимых записях"], TEAL, 13)
s += card(20, 4.75, 1.66, 3.88, 4.40, "БАЗА ДАННЫХ", ["recordings → annotations → reviews", "start_sec / end_sec / species_slug", "license, observer, origin, model_runs"], GOLD, 13)
s += card(30, 8.72, 1.66, 3.88, 4.40, "ПОЧЕМУ ЭКСПЕРТЫ", ["Им нужен результат и карта", "Они знают вид по слуху", "Две оценки дают κ-согласие"], RED, 13)
s += textbox(45, 1.0, 6.28, 11.35, .46, "Прототип на Flutter: записал → выделил интервал → указал вид → SQLite + outbox → позже сервер и дообучение.", 15, WHITE, True)
s += footer(46, 11); slides.append(slide_xml(s))

# 12 — diagnostic smoke test: numbers are not model quality
s = header(12, "Диагностический smoke-test: числа ≠ качество модели", "Технический прогон 3 эпохи; research_valid = false, diagnostic_only = true")
s += card(10, .78, 1.66, 3.88, 4.40, "ЧТО ПРОВЕРЕНО", ["Конвейер log-Mel + EfficientNet-B0 запущен", "Group split и checkpoint по validation", "90 файлов без reviewed=true"], TEAL, 13)
s += card(20, 4.75, 1.66, 3.88, 4.40, "ПОЧЕМУ НЕ ОЦЕНКА", ["1 целевая запись в val и в test", "test: 15 шумов / 1 цапля; F1 цапли = 0", "accuracy 0.938 — дисбаланс 15:1"], GOLD, 13)
s += card(30, 8.72, 1.66, 3.88, 4.40, "ПОРОГИ", ["decision threshold = 1.0 из validation", "coverage = 1.0; отказов не было", "Нужны 3+ проверенных источника на класс"], RED, 13)
s += textbox(45, 1.0, 6.28, 11.35, .46, "Вывод: проверен код, а не обобщение модели. Матрица 15,0 / 1,0 — единственная цапля названа фоном.", 15, RED, True)
s += footer(46, 12); slides.append(slide_xml(s))

# 13 — close
s = [shape_xml(2,"Closing panel",.66,.72,12.0,5.95,fill=PANEL,line="31566A",radius=True)]
s += [textbox(3,1.15,1.22,10.95,.55,"ИТОГОВАЯ ИДЕЯ",13,TEAL,True)]
s += [textbox(4,1.1,2.0,10.9,1.15,"Не «нейросеть вместо орнитолога»,\nа ускоритель экспертной работы.",27,WHITE,True)]
s += [textbox(5,1.15,3.72,10.7,.85,"Модель находит кандидатов. Специалист подтверждает.\nПроверенные данные помогают следующей версии модели.",18,MUTED)]
s += [textbox(6,1.15,5.25,10.7,.55,"Первый шаг: проверить данные, затем обучить честный baseline.",17,GOLD,True)]
s += footer(7,13); slides.append(slide_xml(s))


def make_pptx() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    content_types = ['<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
                     '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
                     '<Default Extension="xml" ContentType="application/xml"/>',
                     '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>',
                     '<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>',
                     '<Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>',
                     '<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>']
    content_types += [f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>' for i in range(1,len(slides)+1)]
    content_types.append('</Types>')
    pres_ids = ''.join(f'<p:sldId id="{255+i}" r:id="rId{i+2}"/>' for i in range(len(slides)))
    pres = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            '<p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
            f'<p:sldIdLst>{pres_ids}</p:sldIdLst><p:sldSz cx="{e(W)}" cy="{e(H)}" type="screen16x9"/><p:notesSz cx="{e(7.5)}" cy="{e(10)}"/></p:presentation>')
    rels = ['<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">',
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>']
    rels += [f'<Relationship Id="rId{i+2}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i+1}.xml"/>' for i in range(len(slides))]
    rels.append('</Relationships>')
    master = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
              '<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
              '<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr></p:spTree></p:cSld>'
              '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'
              '<p:sldLayoutIdLst><p:sldLayoutId id="1" r:id="rId1"/></p:sldLayoutIdLst><p:txStyles><p:titleStyle/><p:bodyStyle/><p:otherStyle/></p:txStyles></p:sldMaster>')
    layout = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
              '<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank" preserve="1">'
              '<p:cSld name="Blank"><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr></p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>')
    theme = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
             '<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="Phoenix Bolotni"><a:themeElements><a:clrScheme name="Phoenix"><a:dk1><a:srgbClr val="102333"/></a:dk1><a:lt1><a:srgbClr val="F4F7F8"/></a:lt1><a:dk2><a:srgbClr val="1B3446"/></a:dk2><a:lt2><a:srgbClr val="B8C8D2"/></a:lt2><a:accent1><a:srgbClr val="46D6C1"/></a:accent1><a:accent2><a:srgbClr val="F3BD62"/></a:accent2><a:accent3><a:srgbClr val="FF887A"/></a:accent3><a:accent4><a:srgbClr val="31566A"/></a:accent4><a:accent5><a:srgbClr val="7C9AA9"/></a:accent5><a:accent6><a:srgbClr val="FFFFFF"/></a:accent6><a:hlink><a:srgbClr val="46D6C1"/></a:hlink><a:folHlink><a:srgbClr val="F3BD62"/></a:folHlink></a:clrScheme><a:fontScheme name="Phoenix"><a:majorFont><a:latin typeface="Aptos Display"/><a:ea typeface="Aptos Display"/><a:cs typeface="Aptos Display"/></a:majorFont><a:minorFont><a:latin typeface="Aptos"/><a:ea typeface="Aptos"/><a:cs typeface="Aptos"/></a:minorFont></a:fontScheme><a:fmtScheme name="Phoenix"><a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst><a:lnStyleLst><a:ln w="6350"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst><a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst><a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst></a:fmtScheme></a:themeElements></a:theme>')
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", "".join(content_types))
        z.writestr("_rels/.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/></Relationships>')
        z.writestr("ppt/presentation.xml", pres)
        z.writestr("ppt/_rels/presentation.xml.rels", "".join(rels))
        z.writestr("ppt/slideMasters/slideMaster1.xml", master)
        z.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/><Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/></Relationships>')
        z.writestr("ppt/slideLayouts/slideLayout1.xml", layout)
        z.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/></Relationships>')
        z.writestr("ppt/theme/theme1.xml", theme)
        for i, slide in enumerate(slides, 1):
            z.writestr(f"ppt/slides/slide{i}.xml", slide)
            z.writestr(f"ppt/slides/_rels/slide{i}.xml.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/></Relationships>')
    print(f"Wrote {OUT} ({len(slides)} slides)")


if __name__ == "__main__":
    make_pptx()
