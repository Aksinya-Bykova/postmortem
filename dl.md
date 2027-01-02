---
layout: default
title: Deep Learning
---

## Оглавление
* TOC
{:toc}
# История
Идее нейросетей больше полувека В конце 1950-х Фрэнк Розенблатт собрал первый перцептрон, но уже в 1969 году математики доказали, что он не решает даже простейшую задачу XOR, и индустрия ушла в первую «зиму ИИ». В 1980-х Джеффри Хинтон и Ян Лекун научились обучать многослойные и свёрточные сети, но на практике те всё равно проигрывали более простым и быстрым алгоритмам вроде SVM и градиентного бустинга. Более того, в научном сообществе нейросети долгое время даже считались чем-то маргинальным.

Всё изменилось, когда появились GPU и оказалось, что с их помощью можно обучать нейросети. Чуть позже я объясню, в чём связь. Итак, что же делает видеокарта и что было до этого? Есть расхожее мнение, что видеокарты появились для того, чтобы в играх можно было делать ray tracing. Я спросила своего папу, который занимался видеоиграми в 90-ых и 00-ых, и оказалось, что это не совсем так. Разберёмся глубже.

До видеокарт графику делали на обычном процессоре, из-за чего картинка выглядела не очень красиво и страшно долго загружалась, даже при всех хакерских оптимизациях. Для примера того, как выглядела графика раньше, покажу клип ["Dire Straits — «Money for Nothing» (1985)"](https://www.youtube.com/watch?v=wTP2RUD_cL0). На церемонии MTV Video Music Awards 1986 клип получил 11 номинаций и выиграл 2 главные награды. Сделать такую графику было очень-очень дорого.

<figure>
  <img
    src="{{ '/assets/Screenshot from 2027-01-01 03-15-05.png' | relative_url }}"
  >
  <img
    src="{{ '/assets/Screenshot from 2027-01-01 03-15-17.png' | relative_url }}"
  >
</figure>

В этом клипе много что выглядит странно по сегодняшним меркам, но самое, пожалуй, заметное, что все фигуры очень плоские и рубленые, нет плавной светотени.

<figure>
  <img
    src="{{ '/assets/Screenshot from 2027-01-01 03-25-25.png' | relative_url }}"
  >
</figure>

Мне объяснили, что решение отражения света делает формула Ламберта:

Интенсивность отражённого света $I$ прямо пропорциональна косинусу угла $\theta$ между нормалью к поверхности $\mathbf{N}$ и вектором направления на источник света $\mathbf{L}$:

$$
I = I_{\text{light}} \cdot k_d \cdot \cos\theta
$$

- $I_{\text{light}}$ — яркость (интенсивность) самого источника света.
- $k_d$ — коэффициент диффузного отражения материала (цвет/альбедо поверхности от 0 до 1).
- $\theta$ — угол падения луча (между перпендикуляром к поверхности и лучом света).

Note: косинус и скалярное произведение - это одно и то же для нормированных векторов. Первое поколение видеокарт с GPU было по сути машинами по обсчёту скалярного произведения.

Для мира машинного обучения первое большое событие - это появление CUDA (Compute Unified Device Architecture), по сути удобная надстройка над Си. До этого учёные уже хотели программировать на видеокартах и хакерскими путями умудрялись писать под игровые графические интерфейсы. В какой-то момент это привлекло внимание Nvidia: университетские лаборатории загадочно скупали игровое железо и даже написали про это статьи, и в дальнейшем  Nvidia переманила ключевых людей из одной такой лаборатории (сначала в 2004 году наняла аспиранта Яна Бака, автора языка Brook, а позже в 2009 году пригласила на пост главного научного сотрудника главу кафедры компьютерных наук Стэнфорда Билла Дэлли). Разумеется, учёные хотели новые инструменты. Именно в этой точке истории для Nvidia возник острый вопрос: дальше заниматься разработкой для игр или для науки? Поскольку мы тут собрались, можно догадаться, что сделали ставку на науку, и может показаться, что это нечто само собой разумеющееся, но в тот момент это было непопулярное и очень рискованное решение.

Позиция Дженсена Хуанга (CEO Nvidia) была: не просто потратить ресурсы на науку, а вообще сделать все видеокарты с поддержкой CUDA. Он настаивал на том, что это единственный способ создать массовый рынок для вычислений на GPU (использования графических чипов в науке и ИИ). Рынок научных суперкомпьютеров был крошечным - если делать для него отдельный процессор, он будет стоить тысячи долларов, выходить раз в три года и отставать по технологиям. Чтобы дать учёным дешёвый суперкомпьютер, нужно спрятать научную архитектуру внутри массовой игровой видеокарты, которую покупают миллионы геймеров по всему миру. Интерес был в том, чтобы занять новый рынок - рынок видеоигр уже был сильно перегрет.

> «I’d rather be a market maker, market creator than a market taker... If there are no customers, there are no competitors either.»
Перевод: «Я предпочитаю быть создателем рынка, а не тем, кто отбирает долю на чужом... Если нет клиентов, то нет и конкурентов».
>
> «We decided to build something where we are sure there are no customers... If we don’t build it, they can’t come.»
Перевод: «Мы решили создать нечто такое, где мы точно знали, что клиентов нет... Если мы этого не построим, они не придут».
>
> *Дженсен Хуанг*

<figure>
  <img
    src="{{ '/assets/thumbs_b_c_a9ea885ad9fa566d500c0b00e32f0242.jpg' | relative_url }}"
  >
</figure>

В чём же была проблема? Очевидно, платить лишние деньги ради каких-то учёных никто не хотел. Установка CUDA для покупателей обошлась как подорожание карт на 20-30%. В это время конкуренты ATI продавали карты примерно в два раза дешевле. В 2008 году компания стала убыточной и акции Nvidia рухнули на 80%. Стоит сделать оговорку, что в этом году был крупный финансовый кризис, но CUDA тоже внесла свой вклад.

<figure>
  <img
    src="{{ '/assets/Screenshot from 2027-01-02 06-03-38.png' | relative_url }}"
  >
  <figcaption>
    Источник: <a href="https://finance.yahoo.com/chart/NVDA/#eyJsYXlvdXQiOnsiaW50ZXJ2YWwiOiJtb250aCIsInBlcmlvZGljaXR5IjoxLCJ0aW1lVW5pdCI6bnVsbCwiY2FuZGxlV2lkdGgiOjQuNDM3NSwiZmxpcHBlZCI6ZmFsc2UsInZvbHVtZVVuZGVybGF5Ijp0cnVlLCJhZGoiOnRydWUsImNyb3NzaGFpciI6dHJ1ZSwiY2hhcnRUeXBlIjoibW91bnRhaW4iLCJleHRlbmRlZCI6ZmFsc2UsIm1hcmtldFNlc3Npb25zIjp7fSwiYWdncmVnYXRpb25UeXBlIjoib2hsYyIsImNoYXJ0U2NhbGUiOiJsb2ciLCJzdHVkaWVzIjp7IuKAjHZvbCB1bmRy4oCMIjp7InR5cGUiOiJ2b2wgdW5kciIsImlucHV0cyI6eyJTZXJpZXMiOiJzZXJpZXMiLCJpZCI6IuKAjHZvbCB1bmRy4oCMIiwiZGlzcGxheSI6IuKAjHZvbCB1bmRy4oCMIn0sIm91dHB1dHMiOnsiVXAgVm9sdW1lIjoiIzBkYmQ2ZWVlIiwiRG93biBWb2x1bWUiOiIjZmY1NTQ3ZWUifSwicGFuZWwiOiJjaGFydCIsInBhcmFtZXRlcnMiOnsiY2hhcnROYW1lIjoiY2hhcnQiLCJlZGl0TW9kZSI6dHJ1ZSwicGFuZWxOYW1lIjoiY2hhcnQifSwiZGlzYWJsZWQiOmZhbHNlfX0sInBhbmVscyI6eyJjaGFydCI6eyJwZXJjZW50IjoxLCJkaXNwbGF5IjoiTlZEQSIsImNoYXJ0TmFtZSI6ImNoYXJ0IiwiaW5kZXgiOjAsInlBeGlzIjp7Im5hbWUiOiJjaGFydCIsInBvc2l0aW9uIjpudWxsfSwieWF4aXNMSFMiOltdLCJ5YXhpc1JIUyI6WyJjaGFydCIsIuKAjHZvbCB1bmRy4oCMIl19fSwic2V0U3BhbiI6eyJiYXNlIjoiYWxsIiwibXVsdGlwbGllciI6MX0sIm91dGxpZXJzIjpmYWxzZSwiYW5pbWF0aW9uIjp0cnVlLCJoZWFkc1VwIjp7InN0YXRpYyI6dHJ1ZSwiZHluYW1pYyI6ZmFsc2UsImZsb2F0aW5nIjpmYWxzZX0sImxpbmVXaWR0aCI6MiwiZnVsbFNjcmVlbiI6dHJ1ZSwic3RyaXBlZEJhY2tncm91bmQiOnRydWUsImNvbG9yIjoiIzAwODFmMiIsImNyb3NzaGFpclN0aWNreSI6ZmFsc2UsImRvbnRTYXZlUmFuZ2VUb0xheW91dCI6dHJ1ZSwic3ltYm9scyI6W3sic3ltYm9sIjoiTlZEQSIsInN5bWJvbE9iamVjdCI6eyJzeW1ib2wiOiJOVkRBIiwicXVvdGVUeXBlIjoiRVFVSVRZIiwiZXhjaGFuZ2VUaW1lWm9uZSI6IkFtZXJpY2EvTmV3X1lvcmsiLCJwZXJpb2QxIjo5MTcwMTU0MDAsInBlcmlvZDIiOjE3OTg4NjI0MDB9LCJwZXJpb2RpY2l0eSI6MSwiaW50ZXJ2YWwiOiJtb250aCIsInRpbWVVbml0IjpudWxsLCJzZXRTcGFuIjp7ImJhc2UiOiJhbGwiLCJtdWx0aXBsaWVyIjoxfX1dLCJyZW5kZXJlcnMiOltdfSwiZXZlbnRzIjp7ImRpdnMiOnRydWUsInNwbGl0cyI6dHJ1ZSwidHJhZGluZ0hvcml6b24iOiJub25lIiwic2lnRGV2RXZlbnRzIjpbXX0sImRyYXdpbmdzIjpudWxsLCJwcmVmZXJlbmNlcyI6e319">Yahoo Finance</a>
  </figcaption>
</figure>

Следующее значимое событие в этой истории - это работа "Large-scale Deep Unsupervised Learning using Graphics Processors", Эндрю Ын и его аспиранты (Стэнфорд), 2009 год. Они обучили глубокую нейросеть со 100 миллионами параметров на одной видеокарте NVIDIA GeForce GTX 280. Получилось, что видеокарта за несколько сотен долларов справилась с задачей в 72,6 раза быстрее, чем двухъядерный процессор Intel Core 2 Duo. То, на что раньше уходили недели, стало считаться за сутки. Акциям Nvidia это не помогло, но это был один из первых сигналов, что направление верное.

Наконец, самое громкое событие, о котором вы, возможно, слышали - это AlexNet (ImageNet Classification with Deep Convolutional Neural Networks), 2012. Его часто упоминают в курсах по машинному обучению и не зря. На момент, когда я пишу этот текст (1 января 2027 год), у статьи больше 205 тысяч цитирований в Google Scholar. Пожалуй, я не хочу писать длинное эссе, в книге "Создатели искуственнного гения", Метц очень подробно описана эта история.

Основные герои: Джеффри Хинтон (64 года), 30 лет верил в нейросети, пока над ним смеялись; Илья Суцкевер (аспирант Хинтона), будущий главный учёный OpenAI; Алекс Крижевский (аспирант Хинтона), гений C++ и CUDA.

<figure>
  <img
    src="{{ '/assets/hinton_team.jpeg' | relative_url }}"
  >
</figure>

История в очень американском стиле. У лаборатории Хинтона не было денег на суперкомпьютер, поэтому Крижевский собрал обычный системный блок у себя в спальне в доме родителей в Торонто. Внутри стояли две обычные игровые видеокарты NVIDIA GeForce GTX 580 с 3 ГБ видеопамяти каждая (куплены в магазине электроники примерно по $500 за штуку), и Крижевский смог на них распараллелить сеть на 60 миллионов параметров. Обучение длилось 5–6 дней без остановки. Две топовые игровые карты гудели на полную мощность и работали как обогреватель - в спальне стояла невыносимая жара, но Крижевский боялся даже открыть окно или перезагрузить компьютер, чтобы не сбить процесс. Подробности архитектуры здесь описывать не буду, но скажу, что она содержала очень умные хаки.

Каждый год учёные со всего мира соревновались в конкурсе ILSVRC (ImageNet): нужно было научить программу распознавать 1000 категорий объектов на фотографиях (от пород собак до пылесосов). До 2012 года лучшие классические алгоритмы (написанные вручную правила поиска углов и текстур - SIFT, HOG и т. д.) снижали ошибку по полпроцента в год и держались на уровне 26,2%. Команда Хинтона с AlexNet добилась 15,3%, и это был просто бешеный SOTA успех.

<figure>
  <img
    src="{{ '/assets/inbox_11732540_2ed7bc2ec380a6727f8c1f393918057b_yiumlsrjn.png' | relative_url }}"
  >
</figure>

Более того, сразу после победы Хинтон, Суцкевер и Крижевский зарегистрировали компанию DNNresearch - у неё не было ни продукта, ни офиса, ни патентов, только трое учёных. Осенью 2012 года во время конференции на озере Тахо (Невада) Хинтон устроил закрытый аукцион прямо в своём гостиничном номере, и за них торговались Google, Microsoft, Baidu и DeepMind. Начав с нескольких миллионов, торги каждый час поднимались на миллион вверх. На отметке $44 миллиона китайская Baidu предложила ещё больше, но Хинтон остановил аукцион и выбрал Google, посчитав, что там у них будет больше научной свободы.

Впрочем, несмотря на громкий успех классический ML не умер и бустинг даже стал очень популярен. В реальном бизнесе (банки, реклама, поиск, рекомендательные ленты) нейросети поначалу проигрывали на обычных таблицах: они долго обучались, требовали дорогих GPU и легко переобучались на небольших наборах данных. в 2014 году вышел XGBoost, в 2016 - LightGBM, а в 2017 - CatBoost (кстати, из Яндекса). Бустинги и по сей день популярная архитектура, такая рабочая лошадка в проде. Однако на неструктурированных данных (текст, картинка, звук) бустинги довольно беспомощны и мир всё же перешёл на нейросети.

<figure>
  <img
    src="{{ '/assets/catboost.jpeg' | relative_url }}"
  >
</figure>

Note: я делала разбор статьи Йошуа Бенджио, чтобы ответить себе на глупый вопрос "а почему бы не решать все проблемы с помощью бустинга?". На это есть вполне конкретные математические причины: [ссылка](https://aksinya-bykova.github.io/postmortem/tree#%D0%BF%D0%BE%D1%87%D0%B5%D0%BC%D1%83-%D0%B4%D0%B5%D1%80%D0%B5%D0%B2%D1%8C%D1%8F-%D0%BD%D0%B5-%D1%80%D0%B5%D1%88%D0%B0%D1%8E%D1%82-%D0%B2%D1%81%D0%B5-%D0%B7%D0%B0%D0%B4%D0%B0%D1%87%D0%B8-%D0%B2-ml)

Следующие события:
* 2017: Исследователи Google публикуют статью «Attention Is All You Need» и изобретают Трансформер — архитектуру, которая идеально параллелится на тысячи GPU и запускает гонку больших языковых моделей.
* 2018 (вручение в 2019): Хинтон, Лекун и Бенджио получают Премию Тьюринга.

Об этом, впрочем, поговорим позже.

---
Я во многом использовала структуру лекции [Sarath Chandar, EEML 2026](https://www.youtube.com/live/D9AQ0Nw50RM?t=6261&si=BaEcoieuqc_YiJ5K). Это лучшее объяснение нейросетей, что я видела. Каждый переход следует из конкретной проблемы, почему предыдущая техника не работала. И мне нравится, что ничего не отвлекает: если есть какая-то историческая деталь или формула, она по делу. Автору большое спасибо.

By the way, он советует посмотреть этот туториал (это лучшее, что я видел за последнее десятилетие, посмотрите, а потом ещё раз посмотрите): https://www.cs.ubc.ca/~schmidtm/Documents/2026_ICML_Tutorial.pdf

# Постановка задачи
Для простоты пока зафиксируем, что мы будем обсуждать задачу классификации.

Пусть у нас есть входной объект — вектор из $d$ признаков:

$$
x\in \mathbb{R}^{d}
$$

И правильный ответ (метка класса), который в случае бинарной классификации принимает значение $0$ или $1$:

$$
t\in \{0,1\}
$$

В природе существует некоторая идеальная, неизвестная нам зависимость $f^{*}$, которая связывает объект с его правильным ответом:

$$
f^{*}:x\rightarrow t
$$

Мы не знаем саму функцию $f^{*}$, но у нас есть обучающая выборка из $N$ примеров — пар «объект — правильный ответ»:

$$
\mathcal{D}_{tr}=\left\{\left(x^{(i)},t^{(i)}\right)\right\}_{i=1}^{N}
$$

Цель обучения: имея только обучающую выборку $\mathcal{D}_{tr}$, подобрать такую функцию (модель) $f$, чтобы для нового, ранее не виденного объекта $x$ её предсказание $y = f(x)$ было как можно ближе к истинному ответу $t$.

Именно способность модели точно предсказывать ответы на новых данных, которых не было в обучении, называется обобщающей способностью (generalization). Чтобы это вообще было возможно, мы опираемся на гипотезу i.i.d. (independent and identically distributed): предполагаем, что все объекты в обучающей выборке и новые тестовые данные независимы и взяты из одного и того же распределения.

# Линейное разделение объектов
Прежде, чем перейти к нейросетям, обсудим, как вообще можно разделить два класса. Самый простой способ - это линейно разделить объекты.

Чтобы сделать это математически, мы берём признаки объекта $x$, умножаем их на веса $w$, складываем и проводим разделяющую прямую (или гиперплоскость):

$$
\mathbf{w}^{T}\mathbf{x}+b=0
$$

Всё, что оказалось по одну сторону от этой прямой (где значение больше нуля), мы относим к одному классу, всё, что по другую — к другому.

Само число $\mathbf{w}^T\mathbf{x} + b$ может быть любым — от минус бесконечности до плюс бесконечности. Чтобы превратить его в понятную вероятность от $0$ до $1$, мы пропускаем это значение через сигмоиду:

$$
y=\sigma (\mathbf{w}^{T}\mathbf{x}+b)=\frac{1}{1+e^{-(\mathbf{w}^{T}\mathbf{x}+b)}}
$$

Если вероятность на выходе больше $0.5$ — ставим класс 1, если меньше — класс 0. При этом сама граница принятия решения остаётся той же самой прямой линией:

$$
\sigma (\mathbf{w}^{T}\mathbf{x}+b)=0.5\implies \mathbf{w}^{T}\mathbf{x}+b=\sigma ^{-1}(0.5)=\text{const}
$$

Hidden: почему она? Метод максимального правдоподобия.

Note: данные не всегда линейно разделимы (!)

<figure>
  <img
    src="{{ '/assets/graph.png' | relative_url }}"
  >
</figure>

# Gradient Descent
Теперь обсудим, как именно происходит обучение. Нужно найти такие веса $w$, при которых эта ошибка будет минимальной. Для этого используется градиентный спуск (Gradient Descent).

<details markdown="1">
<summary>Как работает градиентный спуск</summary>

Идея простая: мы стоим в случайной точке на графике функции потерь $\mathcal{L}(w)$ и хотим спуститься на самое дно. Градиент $\frac{\partial \mathcal{L}}{\partial w}$ показывает, куда функция растёт быстрее всего, поэтому мы делаем шаг ровно в противоположную сторону:

$$
w=w-\alpha \frac{\partial \mathcal{L}}{\partial w}
$$

- $\frac{\partial \mathcal{L}}{\partial w}$ — градиент, направление наискорейшего роста ошибки.
- $\alpha$ — шаг обучения (learning rate или stepsize), который задаёт, насколько большими шагами мы спускаемся.

На практике градиент можно считать тремя способами:

- Full-batch gradient descent: считаем градиент сразу по всей обучающей выборке из $N$ объектов. Шаг получается точным, но на больших датасетах это слишком долго и дорого по памяти.
- Stochastic gradient descent (SGD): обновляем веса после каждого одного случайного объекта. Шаги получаются шумными и дёргаными, но зато модель учится быстро и иногда за счёт этого шума даже выпрыгивает из локальных минимумов.
- Mini-batch gradient descent: золотая середина, которую используют почти всегда — считаем градиент по небольшим пакетам (батчам), например по 32 или 64 объекта за раз.

</details>

<figure>
  <img
    src="{{ '/assets/image_1441dffc.jpg' | relative_url }}"
  >
</figure>

## Градиентный спуск логистической регрессии

Запишем нашу модель и функцию потерь для выборки из $N$ объектов:

$$
y^{(n)}=\sigma (a^{(n)}),\quad \text{где }a^{(n)}=\mathbf{w}^{T}\mathbf{x}^{(n)}
$$

$$
\mathcal{L}(w)=-\sum _{n=1}^{N}\left[t^{(n)}\ln y^{(n)}+(1-t^{(n)})\ln (1-y^{(n)})\right]\rightarrow \min _{w}
$$

Чтобы найти градиент $\frac{\partial \mathcal{L}}{\partial w}$, раскладываем производную по правилу цепочки (chain rule) для каждого объекта:

$$
\frac{\partial \mathcal{L}}{\partial w}=\sum _{n=1}^{N}\frac{\partial \mathcal{L}}{\partial y^{(n)}}\cdot \frac{\partial y^{(n)}}{\partial a^{(n)}}\cdot \frac{\partial a^{(n)}}{\partial w}
$$

Считаем каждый кусочек по очереди:

1. Производная функции потерь по выходу модели:

    $$
    \frac{\partial \mathcal{L}}{\partial y^{(n)}}=-\frac{t^{(n)}}{y^{(n)}}+\frac{1-t^{(n)}}{1-y^{(n)}}=\frac{y^{(n)}-t^{(n)}}{y^{(n)}(1-y^{(n)})}
    $$

2. Производная сигмоиды (одно из главных её удобств — она выражается через саму себя):

    $$
    \frac{\partial y^{(n)}}{\partial a^{(n)}}=\sigma (a^{(n)})\bigl(1-\sigma (a^{(n)})\bigr)=y^{(n)}(1-y^{(n)})
    $$

3. Производная линейной части по весам:

    $$
    \frac{\partial a^{(n)}}{\partial w}=\mathbf{x}^{(n)}
    $$

Теперь перемножаем все три части — знаменатель первой дроби и производная сигмоиды идеально сокращаются:

$$
\frac{\partial \mathcal{L}}{\partial w}=\sum _{n=1}^{N}\frac{y^{(n)}-t^{(n)}}{\cancel{y^{(n)}(1-y^{(n)})}}\cdot \cancel{y^{(n)}(1-y^{(n)})}\cdot \mathbf{x}^{(n)}=\sum _{n=1}^{N}\bigl(y^{(n)}-t^{(n)}\bigr)\mathbf{x}^{(n)}
$$

В итоге сложная формула с логарифмами и экспонентами схлопывается в элементарное выражение: градиент равен просто разнице между предсказанием модели и правильным ответом $(y^{(n)} - t^{(n)})$, умноженной на вектор признаков $\mathbf{x}^{(n)}$.


# XOR problem
В 1957–1958 годах появились перцептрон Розенблатта и логистическая регрессия Кокса. В прессе тогда поднялся сильный шум: в The New York Times писали, что эти алгоритмы скоро научатся ходить, говорить и осознавать себя. 

<figure>
  <img
    src="{{ '/assets/ny_times.jpeg' | relative_url }}"
  >
</figure>


Но в 1969 году Минский и Пейперт спустили всех на землю обычной задачей XOR. Оказалось, что ни перцептрон, ни логистическая регрессия её не решают — они умеют проводить только одну прямую линию между классами, а точки XOR стоят по диагонали так, что одной прямой их не разделить.

| $x_1$ | $x_2$ | $\text{XOR}$ |
| :---: | :---: | :---: |
| $0$ | $0$ | $0$ |
| $0$ | $1$ | $1$ |
| $1$ | $0$ | $1$ |
| $1$ | $1$ | $0$ |

<figure>
  <img
    src="{{ '/assets/image_c9806bf2.jpg' | relative_url }}"
  >
</figure>



# Нейросеть
С отсуствием линейной разделимости можно бороться с помощью преобразований признаков, это называется feature engineering. Возможно, вы ранее с этим уже сталкивались.

| $\phi_1 = \text{AND}(x_1, \bar{x}_2)$ | $\phi_2 = \text{AND}(\bar{x}_1, x_2)$ | $\text{XOR}$ |
| :---: | :---: | :---: |
| $0$ | $0$ | $0$ |
| $0$ | $1$ | $1$ |
| $1$ | $0$ | $1$ |
| $0$ | $0$ | $0$ |

<figure>
  <img
    src="{{ '/assets/image_258b9ed3.jpg' | relative_url }}"
  >
</figure>

Впрочем, нам на самом деле хотелось бы, чтобы не надо было ничего делать руками. Вместо того чтобы вручную придумывать признаки вроде углов, краёв или сочетаний слов, сеть сама находит полезные комбинации на данных, а на ранних этапах обучения представлений иногда даже учится на простых задачах реконструкции или предсказания. Это не отменяет задачу полностью - архитектура, данные и функция потерь всё равно задают рамки, но избавляет от ручного конструирования признаков под каждый частный случай.

**Representation learning.** Вместо того чтобы задавать признаки $\phi _{i}$ вручную, мы можем вычислять их с помощью таких же логистических регрессий с обучаемыми весами. Для этого мы ставим перед нашей финальной логистической регрессией ещё один слой элементов.

Получается архитектура из трёх частей:

1. Входной слой (Input layer): принимает исходный вектор признаков $x$.

2. Скрытый слой (Hidden / Projection layer): нейроны, связанные со всеми входами. Каждый нейрон умножает $x$ на свои веса $W^{(1)}$, прибавляет сдвиг $b^{(1)}$ и применяет нелинейную функцию активации $g$:

    $$
    h(x)=g\bigl(W^{(1)T}x+b^{(1)}\bigr)
    $$

    Именно этот слой автоматически формирует новое, удобное пространство признаков (делает feature engineering за нас).

3. Выходной слой (Output layer / Classifier): знакомая нам логистическая регрессия, которая работает уже с новыми признаками $h(x)$ и проводит в них разделяющую гиперплоскость:

    $$
    y=\sigma \bigl(W^{(2)T}h(x)+b^{(2)}\bigr)
    $$

    (Note: функция $g$ в скрытом слое обязана быть нелинейной. Если её убрать, два линейных умножения матриц $W^{(1)}$ и $W^{(2)}$ схлопнутся в одно, и вся сеть выродится в обычную линейную модель).

Эту базовую конструкцию в литературе называют четырьмя взаимозаменяемыми терминами:
- **Multi-layer Perceptron (MLP)** — многослойный перцептрон;
- **Neural Network (NN)** — нейронная сеть;
- **Feed-forward NN** — сеть прямого распространения (сигнал идёт строго от входа к выходу, без циклов);
- **Fully Connected NN** — полносвязная сеть (каждый нейрон одного слоя соединён со всеми нейронами следующего).

Если обобщить эту запись на произвольный слой нейросети, его работа всегда делится на два шага:

1. **Предактивация (pre-activation)** — линейное преобразование входа:

    $$
    a(x) = W^{(1)T}x + b^{(1)}
    $$

2. **Активация (activation)** — поэлементное применение нелинейной функции $g$:

    $$
    h(x) = g\bigl(a(x)\bigr)
    $$


**Теорема**

> For every squashing function $\Psi$, every $r$, and every probability measure $\mu$ on $(R^r, B^r)$, $\Sigma^r(\Psi)$ is uniformly dense on compacta in $C^r$ and $\rho_\mu$-dense in $M^r$.
>
> In other words, standard feedforward networks with only a single hidden layer can approximate any continuous function uniformly on any compact set and any measurable function arbitrarily well in the $\rho_\mu$ metric, regardless of the squashing function $\Psi$ (continuous or not), regardless of the dimension of the input space $r$, and regardless of the input space environment $\mu$. Thus, $\Sigma$ networks are also universal approximators.
>
> — *Theorem 2.4, Hornik, K., Stinchcombe, M., & White, H. (1989). Multilayer feedforward networks are universal approximators. Neural Networks, 2(5), 359–366.*

Формально такой конструкции (одного скрытого слоя) достаточно, чтобы с любой точностью приблизить любую непрерывную функцию (это утверждает универсальная теорема аппроксимации). Теоретически любая сложная граница между классами строится с помощью одного такого слоя.

Нюанс в количестве нейронов: чтобы одним слоем описать сложную зависимость (например, распознать объект на фотографии), нейронов в этом единственном слое понадобится экспоненциально много — в пределе, бесконечно много. Обучить такую сверхширокую модель на реальных данных невозможно.

<figure>
  <img
    src="{{ '/assets/image_b379b68d.jpg' | relative_url }}"
  >
</figure>

----
# Обучение глубокой нейросети

Когда слоёв становится несколько, схема работы сети превращается в цепочку последовательных преобразований:

$$
x \xrightarrow{W^{(1)}} h_1 \xrightarrow{W^{(2)}} h_2 \xrightarrow{W^{(3)}} y
$$

Каждый скрытый слой понемногу перестраивает пространство признаков, пока данные не станут линейно разделимыми для финального классификатора. 

По сути нейросеть делает это:

<figure>
  <img
    src="{{ '/assets/nn_as_linear.png' | relative_url }}"
  >
</figure>

Эту идею я увидела в [лекции Sarath Chandar на EEML 2026](https://www.youtube.com/live/D9AQ0Nw50RM?t=6261&si=BaEcoieuqc_YiJ5K). Это потрясающая лекция, я иначе взглянула на привычные вещи, очень круто.

## Backpropogation
Чтобы обучить такую сеть градиентным спуском, нам нужно уметь считать производную функции потерь $\mathcal{L}$ по весам **каждого** слоя — в том числе и самого первого, $W^{(1)}$, который находится далеко от выхода.

<figure>
  <img
    src="{{ '/assets/image_da37bc4e.jpg' | relative_url }}"
  >
</figure>

Для этого используем правило цепочки (chain rule). Чтобы добраться от ошибки $\mathcal{L}$ на выходе до весов первого слоя $W^{(1)}$, мы последовательно дифференцируем всю цепочку слоёв с конца в начало:

$$
\frac{\partial \mathcal{L}}{\partial W^{(1)}} = \frac{\partial \mathcal{L}}{\partial y} \cdot \frac{\partial y}{\partial h_2} \cdot \left(\frac{\partial h_2}{\partial h_1}\right) \cdot \frac{\partial h_1}{\partial W^{(1)}}
$$

Каждый такой промежуточный множитель устроен однотипно — например, для перехода между скрытыми слоями:

$$
\begin{aligned}
\frac{\partial h_2}{\partial h_1} &= \frac{\partial}{\partial h_1}\Bigl[\sigma\bigl(W^{(2)}h_1 + b^{(2)}\bigr)\Bigr] \\
&= \sigma'\bigl(W^{(2)}h_1 + b^{(2)}\bigr) \cdot W^{(2)}
\end{aligned}
$$

Благодаря такой регулярной структуре ошибку можно легко «протащить» от последнего слоя к первому, по пути посчитав градиенты для всех матриц весов $W^{(3)}, W^{(2)}, W^{(1)}$. Этот алгоритм называется **обратным распространением ошибки (backpropagation)**.

В итоге градиентный спуск одновременно обучает всю систему целиком: скрытые слои сами подбирают удобное представление данных, а выходной слой учится проводить в нём разделяющую границу.


# Связь с GPU
Наконец, можно заметить, что нейрон - это по сути аффинное преобразование. То самое, которое используют в 3D-графике! Математически нейрон и поворот/перенос/зеркальная симметрия/растяжение/etc. - это одно и то же.

<figure>
  <img
    src="{{ '/assets/linear.jpg' | relative_url }}"
  >
</figure>

<figure>
  <img
    src="{{ '/assets/quake.jpeg' | relative_url }}"
    alt="Quake от id Software"
  >
  <figcaption>Quake от id Software</figcaption>
</figure>

В мощных моделях гигантское количество слоёв, и именно поэтому нужны специальные GPU, которые делают все эти математические операции гораздо быстрее, чем процессор. Наука и бизнес очень тесно связаны, и я считаю, что важно смотреть на вещи с разных сторон. Позже можно будет обсудить Bitter Lesson и причины событий, которые сейчас можно видеть в новостях.

Вот график Nvidia теперь:

<figure>
  <img
    src="{{ '/assets/Screenshot from 2027-01-02 06-13-38.png' | relative_url }}"
  >
  <figcaption>
    Источник: <a href="https://finance.yahoo.com/chart/NVDA/#eyJsYXlvdXQiOnsiaW50ZXJ2YWwiOiJtb250aCIsInBlcmlvZGljaXR5IjoxLCJ0aW1lVW5pdCI6bnVsbCwiY2FuZGxlV2lkdGgiOjQuNDM3NSwiZmxpcHBlZCI6ZmFsc2UsInZvbHVtZVVuZGVybGF5Ijp0cnVlLCJhZGoiOnRydWUsImNyb3NzaGFpciI6dHJ1ZSwiY2hhcnRUeXBlIjoibW91bnRhaW4iLCJleHRlbmRlZCI6ZmFsc2UsIm1hcmtldFNlc3Npb25zIjp7fSwiYWdncmVnYXRpb25UeXBlIjoib2hsYyIsImNoYXJ0U2NhbGUiOiJsb2ciLCJzdHVkaWVzIjp7IuKAjHZvbCB1bmRy4oCMIjp7InR5cGUiOiJ2b2wgdW5kciIsImlucHV0cyI6eyJTZXJpZXMiOiJzZXJpZXMiLCJpZCI6IuKAjHZvbCB1bmRy4oCMIiwiZGlzcGxheSI6IuKAjHZvbCB1bmRy4oCMIn0sIm91dHB1dHMiOnsiVXAgVm9sdW1lIjoiIzBkYmQ2ZWVlIiwiRG93biBWb2x1bWUiOiIjZmY1NTQ3ZWUifSwicGFuZWwiOiJjaGFydCIsInBhcmFtZXRlcnMiOnsiY2hhcnROYW1lIjoiY2hhcnQiLCJlZGl0TW9kZSI6dHJ1ZSwicGFuZWxOYW1lIjoiY2hhcnQifSwiZGlzYWJsZWQiOmZhbHNlfX0sInBhbmVscyI6eyJjaGFydCI6eyJwZXJjZW50IjoxLCJkaXNwbGF5IjoiTlZEQSIsImNoYXJ0TmFtZSI6ImNoYXJ0IiwiaW5kZXgiOjAsInlBeGlzIjp7Im5hbWUiOiJjaGFydCIsInBvc2l0aW9uIjpudWxsfSwieWF4aXNMSFMiOltdLCJ5YXhpc1JIUyI6WyJjaGFydCIsIuKAjHZvbCB1bmRy4oCMIl19fSwic2V0U3BhbiI6eyJiYXNlIjoiYWxsIiwibXVsdGlwbGllciI6MX0sIm91dGxpZXJzIjpmYWxzZSwiYW5pbWF0aW9uIjp0cnVlLCJoZWFkc1VwIjp7InN0YXRpYyI6dHJ1ZSwiZHluYW1pYyI6ZmFsc2UsImZsb2F0aW5nIjpmYWxzZX0sImxpbmVXaWR0aCI6MiwiZnVsbFNjcmVlbiI6dHJ1ZSwic3RyaXBlZEJhY2tncm91bmQiOnRydWUsImNvbG9yIjoiIzAwODFmMiIsImNyb3NzaGFpclN0aWNreSI6ZmFsc2UsImRvbnRTYXZlUmFuZ2VUb0xheW91dCI6dHJ1ZSwic3ltYm9scyI6W3sic3ltYm9sIjoiTlZEQSIsInN5bWJvbE9iamVjdCI6eyJzeW1ib2wiOiJOVkRBIiwicXVvdGVUeXBlIjoiRVFVSVRZIiwiZXhjaGFuZ2VUaW1lWm9uZSI6IkFtZXJpY2EvTmV3X1lvcmsiLCJwZXJpb2QxIjo5MTcwMTU0MDAsInBlcmlvZDIiOjE3OTg4NjI0MDB9LCJwZXJpb2RpY2l0eSI6MSwiaW50ZXJ2YWwiOiJtb250aCIsInRpbWVVbml0IjpudWxsLCJzZXRTcGFuIjp7ImJhc2UiOiJhbGwiLCJtdWx0aXBsaWVyIjoxfX1dLCJyZW5kZXJlcnMiOltdfSwiZXZlbnRzIjp7ImRpdnMiOnRydWUsInNwbGl0cyI6dHJ1ZSwidHJhZGluZ0hvcml6b24iOiJub25lIiwic2lnRGV2RXZlbnRzIjpbXX0sImRyYXdpbmdzIjpudWxsLCJwcmVmZXJlbmNlcyI6e319">Yahoo Finance</a>
  </figcaption>
</figure>

*Note: в курсе для Сириуса на этом можно остановиться. Мы будем разбираться со слоями в декодере, где используются простейшие MLP. В нашем курсе декодер рассматривается чисто в учебных целях, мы не собираемся создавать модель и оценивать её качество. Ниже разбираются уже практические аспекты с нейросетями.*

# Функция активации
На самом деле функция активация может быть любой, хотя исторически это была сигмоида. По факту выбор активации - это скорее инженерия. На практике чаще всего используют ReLU на скрытых слоях и сигмоиду/softmax на выходном слое.

# Затухание/взрыв градиента

# Переобучение

# Материалы на разбор
Learning Deep Architectures for AI, Yoshua Bengio (2009)

Patterns, Predictions, and Actions: A story about machine learning, Moritz Hardt, Benjamin Recht (2022)

Reinforcement Learning: An Introduction, Richard S. Sutton, Andrew G. Barto

Deep Learning: Foundations and Concepts, Christopher M. Bishop, Hugh Bishop (Springer, 2023)

IFT 6135 — Representation Learning, https://github.com/fwilhelmy/ift6135-representationlearning-coursenotes/blob/main/main.pdf

DLRL Summer School

Hugo Larochelle
