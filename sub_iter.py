from GA_na_niching import *
from tqdm import tqdm
import random
import numpy as np
import time
import ray

@ray.remote(
    num_cpus=1,
    num_gpus=0,
)
def cluster_GA_ray(
    vehicle,
    G_T,
    G_B,
    req,
    CS_Set,
    opts,
    num_loops,
):
    zero = []
    time_rec = 0
    for q in range(num_loops):
        start_time = time.time()
        z = cluster_GA(
            vehicle,
            G_T,
            G_B,
            req,
            CS_Set,
            opts
        )

        end_time = time.time()
        zero.append(z)
        time_rec += end_time - start_time
    time_rec/=num_loops
    return zero, time_rec

def div_pop(sorted_combined_list, G, m, cluster=True, dis=None):
    pop = [item[1] for item in sorted_combined_list]
    fit = [item[0] for item in sorted_combined_list]
    if dis is None:
        dis = dis_pop2(pop, G)
    # 使用层次聚类进行聚类
    if cluster:
        clustering = AgglomerativeClustering(
            n_clusters=m, affinity="precomputed",linkage="average"
        )
        clusters = clustering.fit_predict(dis)
        # 输出聚类结果
        subpop = [[] for _ in range(m)]
        subfit = [[] for _ in range(m)]
        for i in range(len(pop)):
            subpop[clusters[i]].append(pop[i])
            subfit[clusters[i]].append(fit[i])
    return subpop, subfit


def mea_best(subpop, subfit):
    best_pop = []
    best_fit = []
    for i in range(len(subpop)):
        if len(subfit[i]) == 0:
            continue
        best_fit.append(min(subfit[i]))
        min_index = subfit[i].index(best_fit[-1])
        best_pop.append(subpop[i][min_index])

    return best_pop, best_fit

# The GA generates multiple solutions with clustering
def cluster_GA(
    vehicle,
    G_T,
    G_B,
    req,
    CS_Set,
    opts,
    
):
    ga = GA(
        opts.pop_size,
        vehicle,
        G_T,
        G_B,
        req,
        CS_Set,
        opts
    )
    ga.init_population(opts.paths)
    print("BEGIN iNTERAYIONS")
    threshold1 = 20
    for path in opts.paths:
        if len(path) < threshold1:
            threshold1 = 5 + len(path)
    if threshold1 > 5:
        ga.pc += (threshold1 - 5) / 3
        ga.pm += (threshold1 - 5) / 5
    empty = []
    for i in range(len(ga.subpop)):
        if len(ga.subpop[i]) == 0:
            empty.append(i)
    for i in reversed(empty):
        ga.subpop.pop(i)
    for i in range(opts.iters):
        if opts.m > 1 and i % opts.div_th == 0:
            if len(ga.first) > ga.pop_size:
                sample = np.random.choice(ga.first, size=ga.pop_size, replace=False)
            else:
                sample = ga.first
            ga.pop.extend(sample)
            for subp in ga.subpop:
                ga.pop.extend(subp)
            ga.pop, fitvalue, _, costList, timeList = ga.evaluation(ga.pop)
            ga.pop_div(
                ga.pop,
                w=opts.w,
                costList=costList,
                timeList=timeList,
                k=opts.m,
            )

            empty = []
            for k in range(len(ga.subpop)):
                if len(ga.subpop[k]) == 0:
                    empty.append(k)
            for k in reversed(empty):
                ga.subpop.pop(k)
            ga.pop = []

            # 并行执行iter_subremote函数
        num_c = 2
        num_m = 3
        sele_c = i % num_c
        sele_m = i % num_m
        for j in range(len(ga.subpop)):
            if sele_c == 0:
                ga.segment_match_crossover(ga.subpop[j])
            else:
                ga.point_match_crossover(ga.subpop[j])
            if sele_m == 0:
                ga.route_seg_mutation(ga.subpop[j])
            elif sele_m == 1:
                ga.charge_config_mutation(ga.subpop[j])
            else:
                ga.charge_seq_mutation(ga.subpop[j])
            ga.subpop[j] = ga.repair(ga.subpop[j])
            ga.subpop[j], ga.subfit[j], _, ga.subcost[j], ga.subtime[j] = ga.evaluation(
                ga.subpop[j]
            )
            ga.subpop[j], ga.subfit[j], ga.subcost[j], ga.subtime[j] = (
                ga.roulette_wheel_selection(
                    ga.subpop[j],
                    ga.subfit[j],
                    int(ga.pop_size / len(ga.subpop)),
                    ga.subcost[j],
                    ga.subtime[j],
                    w=opts.w,
                )
            )
            ga.add_archive(
                ga.subpop[j][:3],
                ga.subfit[j][:3],
                ga.subcost[j][:3],
                ga.subtime[j][:3],
                opts.w,
            )

    pop_sota = ga.archive
    for i in range(len(ga.subpop)):
        # pop_sota += ga.subsol[i]
        pop_sota += ga.subpop[i]
    pop_sota, fit2, _, costList, timeList = ga.evaluation(pop_sota)
    unique_elements = list(set(fit2))
    th = (max(unique_elements) - min(unique_elements)) * 0.4 + min(unique_elements)
    th = min(th, 1000)
    # 遍历不重复的元素列表，获取每个元素的索引
    unique_indices = [fit2.index(value) for value in unique_elements if value <= th]
    fit2 = [fit2[i] for i in unique_indices]
    pop_sota = [pop_sota[i] for i in unique_indices]
    pop_sota, fit2, _, costList, timeList = ga.evaluation(pop_sota)
    combined_list = list(zip(fit2, pop_sota, costList, timeList))
    random.shuffle(combined_list)
    pop_sota = [item[1] for item in combined_list]
    cost_sota = [item[2] for item in combined_list]
    time_sota = [item[3] for item in combined_list]
    dis = dis_pop2(
        pop_sota,
        ga.G_T,
        w=opts.w,
        costList=cost_sota,
        timeList=time_sota,
        req=ga.Re,
    )
    m = min(len(combined_list), opts.m)
    if m > 1:
        subpop, subfit = div_pop(combined_list, ga.G_T, m=m, dis=dis)
        bestpop, bestfit = mea_best(subpop, subfit)
    elif m == 1:
        bestpop = [combined_list[0][1]]
    bestpop, bestfit, _, costList, timeList = ga.evaluation(bestpop)
    for i, first in enumerate(bestpop):
        print(first.tostr(ga.G_T) + "--" + str(bestfit[i]))
        print("__________________________________________________")
    dis = dis_pop2(
        bestpop,
        ga.G_T,
        w=opts.w,
        costList=costList,
        timeList=timeList,
        req=ga.Re,
    )
    dis = [list(row) for row in dis]
    for i, d in enumerate(dis):
        d.pop(i)

    if len(bestpop) != 1:
        return_s = [
            max(max(row) for row in dis),
            min(min(row) for row in dis),
            np.mean(dis),
        ]
    else:
        return_s = [0, 0, 0]
    print(
        f"{return_s[0]}+{return_s[1]}+{return_s[2]}"
        + f"{[max(bestfit), min(bestfit), sum(bestfit) / len(bestfit)]}"
    )
    del ga
    f = (
        [max(bestfit), min(bestfit), sum(bestfit) / len(bestfit)]
        + [max(costList), min(costList), sum(costList) / len(costList)]
        + [max(timeList), min(timeList), sum(timeList) / len(timeList)]
        + return_s
    )
    return f

# The GA only generate a single solution without cluster
def Single_GA(popsize, vehicle, G_T, G_B, req, CS_Set, opts):
    ga = GA(
        popsize,
        vehicle,
        G_T,
        G_B,
        req,
        CS_Set,
        opts
    )
    ga.init_population(opts.paths, 100)
    print("BEGIN iNTERAYIONS")
    threshold1 = 20
    for path in opts.paths:
        if len(path) < threshold1:
            threshold1 = 5 + len(path)
    if threshold1 > 5:
        ga.pm += (threshold1 - 5) / 3
        ga.pc += (threshold1 - 5) / 5
    num_c = 2
    num_m = 3
    with tqdm(total=100, desc="Processing", unit="iteration") as pbar:
        for i in range(opts.iters):
            sele_c = i % num_c
            if sele_c == 0:
                ga.segment_match_crossover(ga.pop)
            else:
                ga.point_match_crossover(ga.pop)
            sele_m = i % num_m
            if sele_m == 0:
                ga.route_seg_mutation(ga.pop)
            elif sele_m == 1:
                ga.charge_config_mutation(ga.pop)
            else:
                ga.charge_seq_mutation(ga.pop)
            ga.pop = ga.repair(
                ga.pop,
            )
          
            ga.pop, fitvalue, _, costlist, timelist = ga.evaluation(
                ga.pop,
            )
            if i <=opts.iters:
                min_index = fitvalue.index(min(fitvalue))
                ga.first.append(ga.pop[min_index])
                ga.firstValue.append(fitvalue[min_index])
                ga.pop, *_ = ga.roulette_wheel_selection(
                    ga.pop,
                    fitvalue,
                    ga.pop_size,
                    costlist,
                    timelist,
                    w=None,
                )
                ga.pop.append(ga.first[-1])
            else:
                ga.pop, fitvalue, *_ = ga.selection(
                    ga.pop, fit_value=fitvalue, size=ga.pop_size
                )
            # print(len(ga.firstValue))
            pbar.update(1)
    print(ga.first[-1].tostr(ga.G_T) + "--" + str(ga.firstValue[-1]))
    print("__________________________________________________")
    f = ga.firstValue[-1]
    bestpop, bestfit, _, costList, timeList = ga.evaluation(ga.first)

    del ga
    f = (
        [max(bestfit), min(bestfit), sum(bestfit) / len(bestfit)]
        + [max(costList), min(costList), sum(costList) / len(costList)]
        + [max(timeList), min(timeList), sum(timeList) / len(timeList)]
        + [0, 0, 0]
    )
    return f
