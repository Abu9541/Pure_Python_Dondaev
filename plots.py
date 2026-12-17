import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def experiments(run, metrics, goal, limit, root):
    out = root / 'results'
    out.mkdir(exist_ok=True)
    rows = []

    def trial(label, **options):
        log, switch = run(**options)
        rows.append([label, *metrics(log), switch])
        return log

    def save(name, title, ylabel, xlabel='Время, с'):
        plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.legend(fontsize=9)
        plt.grid(alpha=.25)
        plt.tight_layout()
        plt.savefig(out / (name+'.png'), dpi=220)
        plt.close()

    plt.rcParams['figure.figsize'] = (8, 3.1)
    free = trial('free', control=False)
    t, q = free[:501, :2].T
    plt.plot(t, q, label='Плечо')
    plt.axhline(goal[0], color='grey', ls='--', label='Цель')
    plt.axvline(rows[0][1], color='firebrick', label='Выход из допуска')
    save('free', 'Движение без приводных моментов', 'Угол, рад')
    data = run(control=False, delay=20)[0][:151]
    for i, label in [(3,'Энкодер'), (4,'Энкодер с задержкой 20 мс'),
                     (1,'Истинный угол')]:
        plt.plot(data[:, 0], data[:, i], label=label)
    save('sensor', 'Измерение угла плеча при свободном движении', 'Угол, рад')
    for key, values, axis in [
        ('period', [50,20,19,18,17,16,15,10,5,2,1], 'Частота, Гц'),
        ('delay', [0,5,9,10,11,12,20,50,100,200], 'Задержка, мс')]:
        for v in values:
            trial(key+str(v), **{key:v})
        subset = rows[-len(values):]
        x = [1000/v if key=='period' else v for v in values]
        plt.plot(x, [r[3] for r in subset], 'o-', label='Максимум ошибки')
        plt.axhline(limit, color='firebrick', ls='--', label='Допуск')
        plt.yscale('log')
        plt.xscale('symlog', linthresh=5)
        plt.xticks(x if key=='period' else [0,5,10,20,50,100,200],
                   [f'{v:g}' for v in x] if key=='period'
                   else ['0','5','10','20','50','100','200'])
        if key=='period':
            ticks = [20,50,62.5,100,200,500,1000]
            plt.xticks(ticks, [str(v) for v in ticks])
        save(key, 'Точность удержания за 10 с', 'Ошибка, рад', axis)
    for mode in [False, True]:
        log = trial('fault'+str(mode), fault=True, protect=mode)
        e = abs(log[:, 1:3]-goal).max(axis=1)
        plt.plot(log[:, 0], e, lw=.8, label='С защитой' if mode else 'Без защиты')
    plt.axhline(limit, color='firebrick', ls='--', label='Допуск')
    save('fault', 'Отказ энкодеров на отметке 1 с', 'Ошибка, рад')
    log = trial('offset', offset=.2)
    print('Last outside:', log[abs(log[:,1:3]-goal).max(axis=1)>limit,0][-1])
    for seed in range(10, 15):
        for opts in [dict(period=16), dict(period=17), dict(delay=9), dict(delay=10),
                     dict(delay=11), dict(fault=True), dict(fault=True,protect=True)]:
            trial(str(seed)+str(opts), seed=seed, **opts)
    with (out/'results.csv').open('w', newline='') as f:
        csv.writer(f).writerows([['test','exit_s','rms_rad','peak_rad','switch_s'], *rows])

