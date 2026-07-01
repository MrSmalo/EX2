# שלד הפרויקט והסבר קוד - py_ex2.py

## מטרת הפרויקט

הפרויקט קורא שני קבצי נתונים בפורמט טבלאי מופרד בטאבים:

- `train.txt` - נתוני אימון.
- `test.txt` - נתוני בדיקה.

העמודה האחרונה בכל קובץ היא עמודת הסיווג, וכל העמודות לפניה הן מאפיינים קטגוריאליים.

הקוד מאמן שני מסווגים:

1. עץ החלטה בשיטת ID3.
2. Naive Bayes קטגוריאלי.

לאחר מכן הוא יוצר שני קבצי פלט:

- `output_tree.txt` - מבנה עץ ההחלטה.
- `output.txt` - תחזיות שני המודלים לכל דוגמת בדיקה, ובשורה האחרונה דיוק שני המודלים.

## מבנה קבצים צפוי

```text
EX2/
├── py_ex2.py              # קובץ הקוד הראשי
├── details.txt            # פרטי מגישים
├── train.txt              # קובץ אימון, נדרש בזמן הרצה
├── test.txt               # קובץ בדיקה, נדרש בזמן הרצה
├── output_tree.txt        # נוצר אוטומטית בהרצה
├── output.txt             # נוצר אוטומטית בהרצה
└── PROJECT_SKELETON.md    # שלד והסבר הפרויקט
```

## זרימת הריצה הכללית

```text
main()
│
├── read_data("train.txt")
├── read_data("test.txt")
├── validate_datasets(...)
│
├── build_tree(...)
├── write_tree_file(...)
├── predict_with_tree(...) עבור כל דוגמת בדיקה
│
├── calculate_class_probabilities(...)
├── predict_with_naive_bayes(...) עבור כל דוגמת בדיקה
│
├── calculate_accuracy(...) עבור ID3
├── calculate_accuracy(...) עבור Naive Bayes
│
└── write_predictions_file(...)
```

## פורמט הנתונים

הקוד מצפה לקובץ טקסט שבו הערכים מופרדים באמצעות TAB.

דוגמה:

```text
Outlook	Temperature	Humidity	Wind	Play
Sunny	Hot	High	Weak	No
Overcast	Hot	High	Weak	Yes
Rain	Mild	High	Weak	Yes
```

בדוגמה הזו:

- `Outlook`, `Temperature`, `Humidity`, `Wind` הם מאפיינים.
- `Play` היא עמודת הסיווג.

## חלק 1: טיפול בנתונים

### `read_data(file_name)`

קוראת קובץ `tsv`, כלומר קובץ שבו הערכים מופרדים בטאבים.

מה היא עושה:

- פותחת את הקובץ עם `utf-8-sig`, כדי להתמודד גם עם קבצים שיש בהם BOM.
- מסננת שורות ריקות.
- קוראת את השורה הראשונה ככותרות.
- מוודאת שיש לפחות מאפיין אחד ועמודת סיווג.
- מוודאת שאין שמות עמודות כפולים.
- הופכת כל שורת נתונים למילון.

דוגמת מבנה פנימי:

```python
{
    "Outlook": "Sunny",
    "Temperature": "Hot",
    "Humidity": "High",
    "Wind": "Weak",
    "Play": "No"
}
```

הפונקציה מחזירה:

```python
features, class_name, examples
```

כאשר:

- `features` - רשימת שמות המאפיינים, ללא עמודת הסיווג.
- `class_name` - שם עמודת הסיווג.
- `examples` - רשימת דוגמאות כמילונים.

### `validate_datasets(train_features, train_class, test_features, test_class)`

מוודאת שקובצי האימון והבדיקה משתמשים באותן עמודות בדיוק ובאותו סדר.

אם המבנה שונה, נזרקת שגיאת `ValueError`.

### `count_classes(examples, class_name)`

סופרת כמה פעמים כל ערך סיווג מופיע.

דוגמה לפלט:

```python
{
    "Yes": 9,
    "No": 5
}
```

### `calculate_accuracy(predictions, examples, class_name)`

מקבלת רשימת תחזיות ואת דוגמאות הבדיקה, ומשווה כל תחזית לערך האמיתי בעמודת הסיווג.

הפלט הוא מספר בין `0` ל-`1`.

לדוגמה:

- `1.0` פירושו 100% הצלחה.
- `0.75` פירושו 75% הצלחה.

## חלק 2: עץ החלטה ID3

### `calculate_entropy(examples, class_name)`

מחשבת את האנטרופיה של קבוצת דוגמאות לפי עמודת הסיווג.

הנוסחה:

```text
Entropy(S) = - Σ p(c) * log2(p(c))
```

כאשר `p(c)` היא ההסתברות של מחלקה מסוימת בתוך הקבוצה.

משמעות:

- אנטרופיה `0` - כל הדוגמאות באותה מחלקה.
- אנטרופיה גבוהה יותר - ערבוב גדול יותר בין מחלקות.

### `split_by_attribute(examples, attribute)`

מחלקת את הדוגמאות לקבוצות לפי ערך של מאפיין מסוים.

לדוגמה, עבור `Outlook`:

```python
{
    "Sunny": [...],
    "Overcast": [...],
    "Rain": [...]
}
```

### `calculate_information_gain(examples, attribute, class_name)`

מחשבת כמה מידע מרוויחים אם מפצלים את הדוגמאות לפי מאפיין מסוים.

החישוב:

```text
Gain = Entropy before split - Weighted entropy after split
```

מאפיין עם Gain גבוה יותר נחשב טוב יותר לפיצול.

### `get_majority_class(examples, class_name)`

מחזירה את המחלקה הנפוצה ביותר בקבוצה.

אם יש תיקו, הפונקציה בוחרת את המחלקה שהופיעה ראשונה בסדר הסריקה של הדוגמאות.

השימוש המרכזי:

- כאשר אין יותר מאפיינים לפיצול.
- כאשר בזמן חיזוי עץ ההחלטה נתקל בערך שלא הופיע באימון.

### `all_same_class(examples, class_name)`

בודקת אם כל הדוגמאות בקבוצה שייכות לאותה מחלקה.

אם כן, אין צורך להמשיך לפצל, ואפשר ליצור עלה בעץ.

### `choose_best_attribute(examples, features, class_name)`

עוברת על כל המאפיינים ובוחרת את המאפיין עם ה-Information Gain הגבוה ביותר.

אם יש תיקו, נשאר המאפיין שהופיע ראשון ברשימת המאפיינים.

### `build_tree(examples, features, class_name)`

בונה את עץ ההחלטה בצורה רקורסיבית.

תנאי עצירה:

- אם כל הדוגמאות באותה מחלקה, מוחזר עלה:

```python
{"class": "Yes"}
```

- אם אין יותר מאפיינים לפיצול, מוחזר עלה עם מחלקת הרוב:

```python
{"class": "No"}
```

צומת פנימי נראה כך:

```python
{
    "attribute": "Outlook",
    "majority": "Yes",
    "children": {
        "Sunny": {...},
        "Rain": {...}
    }
}
```

### `predict_with_tree(tree, example)`

מסווגת דוגמה אחת באמצעות עץ ההחלטה.

האלגוריתם:

1. מתחילים בשורש העץ.
2. בודקים את המאפיין של הצומת הנוכחי.
3. עוברים לבן שמתאים לערך של הדוגמה.
4. חוזרים עד שמגיעים לעלה.
5. ערך העלה הוא התחזית.

אם הדוגמה כוללת ערך שלא הופיע באימון עבור אותו צומת, הפונקציה מחזירה את מחלקת הרוב המקומית של הצומת.

### `tree_to_lines(tree, depth=0)`

ממירה את מבנה העץ הפנימי לרשימת שורות טקסט עבור `output_tree.txt`.

היא משתמשת בטאבים ובתו `|` כדי לסמן עומק בעץ.

### `write_tree_file(tree, file_name)`

כותבת את השורות שנוצרו על ידי `tree_to_lines` לקובץ.

## חלק 3: Naive Bayes קטגוריאלי

### `calculate_class_probabilities(examples, class_name)`

מחשבת הסתברות אפריורית לכל מחלקה:

```text
P(class)
```

לדוגמה:

```python
{
    "Yes": 0.64,
    "No": 0.36
}
```

### `calculate_conditional_probability(...)`

מחשבת הסתברות מותנית:

```text
P(attribute=value | class=class_value)
```

לדוגמה:

```text
P(Outlook=Sunny | Play=No)
```

הפונקציה סופרת:

- כמה דוגמאות שייכות למחלקה המבוקשת.
- מתוכן, כמה כוללות את ערך המאפיין המבוקש.

ואז מחלקת:

```text
matching_count / class_count
```

### `calculate_naive_bayes_score(...)`

מחשבת ציון למחלקה אפשרית עבור דוגמה אחת.

החישוב:

```text
score = P(class) * Π P(feature=value | class)
```

הנחת Naive Bayes היא שהמאפיינים בלתי תלויים זה בזה בהינתן המחלקה.

### `predict_with_naive_bayes(...)`

מסווגת דוגמה אחת.

היא מחשבת ציון לכל מחלקה אפשרית, ובוחרת את המחלקה עם הציון הגבוה ביותר.

אם יש תיקו, נשארת המחלקה שהופיעה קודם במילון ההסתברויות.

## חלק 4: כתיבת פלט

### `format_accuracy(accuracy)`

מעצבת דיוק עד חמש ספרות אחרי הנקודה ומסירה אפסים מיותרים.

דוגמאות:

```text
1.00000 -> 1
0.75000 -> 0.75
0.66667 -> 0.66667
```

### `write_predictions_file(...)`

כותבת את הקובץ `output.txt`.

כל שורה מכילה:

```text
tree_prediction	naive_bayes_prediction
```

השורה האחרונה מכילה:

```text
tree_accuracy	naive_bayes_accuracy
```

## חלק 5: פונקציית main

`main()` היא נקודת הכניסה של התוכנית.

היא מבצעת את כל התהליך:

1. קריאת `train.txt`.
2. קריאת `test.txt`.
3. בדיקת התאמה בין הקבצים.
4. אימון עץ ID3.
5. כתיבת `output_tree.txt`.
6. חיזוי עם עץ ההחלטה.
7. חישוב הסתברויות בסיס עבור Naive Bayes.
8. חיזוי עם Naive Bayes.
9. חישוב דיוק לכל מודל.
10. כתיבת `output.txt`.

בסיום מודפסת הודעת הצלחה.

## נקודות חשובות בקוד

- הקוד עובד רק על מאפיינים קטגוריאליים, לא על ערכים רציפים.
- עמודת הסיווג חייבת להיות העמודה האחרונה בקבצי הקלט.
- אין שימוש בספריות חיצוניות, רק `csv` ו-`math`.
- אין Laplace smoothing ב-Naive Bayes. לכן אם ערך מסוים לא הופיע באימון עבור מחלקה מסוימת, ההסתברות המותנית תהיה `0`, וכל הציון של אותה מחלקה יהפוך ל-`0`.
- עץ ההחלטה כן מטפל בערך שלא הופיע באימון, באמצעות מחלקת הרוב בצומת הנוכחי.
- סדר העמודות וסדר הדוגמאות משפיעים על שבירת תיקו.

## איך להריץ

יש לשים באותה תיקייה את הקבצים:

```text
py_ex2.py
train.txt
test.txt
```

ואז להריץ:

```powershell
python .\py_ex2.py
```

לאחר הריצה אמורים להיווצר:

```text
output_tree.txt
output.txt
```

