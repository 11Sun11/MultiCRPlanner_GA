'''
Author: Xin-Can Wang
Date: 2025-06-15 13:15:03
LastEditors: Xin-Can Wang
LastEditTime: 2025-06-15 21:28:35
Description: 
FilePath: /wangxincan/code/Code/main.py
'''
from utility import *
from Con_Net import *
import numpy as np
import time
import networkx as nx
from data_progress import *
from GA_na_niching import *
from sub_iter import *
import csv
from com_algorithm.Greedy import *
from com_algorithm.RH import *
from com_algorithm.TOA import *
from com_algorithm.frvcp import *
from com_algorithm.SP import *
import gc
import ray
import argparse

ray.init()

def get_settings(args=None):
    parser=argparse.ArgumentParser(description="The cluster-based GA for long-distance charge-route planning")
    parser.add_argument("--problem",default="ShenZhen",help="the source of dataset", choices=['California','ShenZhen'])
    # The settings of user demands
    parser.add_argument('-s', '--s', type=int, help='The source of travel', default=0)
    parser.add_argument('-d', '--d', type=int, help='The destination of travel', default=0)
    parser.add_argument('-W', '--W', type=list,  help='The Weight of objective', default=[0.5, 0.5])
    parser.add_argument('-t0', '--t0', type=float, help='The departure time of the trip', default=700)
    parser.add_argument('-min', '--min', type=list, help='The minimum SoC value', default=20)
    parser.add_argument('-max', '--max', type=list, help='The maximum SoC value', default=80)
    parser.add_argument('-aux', '--aux', type=list, help='Flag to enable auxiliary equipment', default=1)
    parser.add_argument('-t_l', '--t_l', type=float, help='The maximum continuous driving time', default=4)
    parser.add_argument('-init', '--init', type=int, help='The initial energy of vehicle', default=60)
    parser.add_argument('-date', '--date', type=int, help='The date of day', default=355)
    parser.add_argument('-week', '--week', type=int, help='The week of day', default=5)
    parser.add_argument('-v', '--v', type=float, help='Expected speed', default=45)
    parser.add_argument('-ph', '--ph', type=float, help='Expected speed', default=1.225)
    parser.add_argument('-pen_factor', '--pen_factor', type=float, help='penalty factor', default=0.4)
    # The setting of vehicle
    # parser.add_argument('-Q', '--Qmax', type=int, help='The maximum energy of vehicle', default=100)
    parser.add_argument('-P', '--P', type=int, help='Auxiliary equipment power', default=450)
    parser.add_argument('-O', '--O', type=list, help='The supported charging technique of vehicle', default=[0,1,2,3])
    parser.add_argument('-M', '--M', type=float, help='The mass of vehicle', default=1400)
    parser.add_argument('-A', '--A', type=float, help='The Front surface area of vehicle', default=3.912)
    parser.add_argument('-C_d', '--C_d', type=float, help='The friction factor of vehicle', default=0.7)
    parser.add_argument('-C_r', '--C_r', type=float, help='The friction factor of vehicle', default=0.01)
    parser.add_argument('-Q', '--Q', type=float, help='The battery capacity of vehicle', default=100)
    parser.add_argument('-eff1', '--eff1', type=float, help='The frist efficiency parameters', default=0.997)
    parser.add_argument('-eff2', '--eff2', type=float, help='The second efficiency parameters', default=0.808)
    parser.add_argument('-eff3', '--eff3', type=float, help='The third efficiency parameters', default=0.153)
    parser.add_argument('-eta_add', '--eta_add', type=float, help='The consumption conversion efficiency', default=0.76)
    parser.add_argument('-eta_re', '--eta_re', type=float, help='The recovery conversion efficiency', default=1.27)
    # The setting of MultiCRPlanner
    parser.add_argument('-pop_size', '--pop_size', type=float, help='The maximum population size', default=30)
    parser.add_argument('-pm', '--pm', type=float, help='The mutation rate', default=0.5)
    parser.add_argument('-pc', '--pc', type=float, help='The cossover rate', default=0.3)
    parser.add_argument('-iters', '--iters', type=int, help='The maxiumum iterations', default=40)
    parser.add_argument('-w', '--w', type=list, help='The wight list to compute the distance among individuals', default=[0.1,0.6,0.3])
    parser.add_argument('-m', '--m', type=int, help='The amount of solutions', default=3)
    parser.add_argument('-div_th', '--div_th', type=int, help='The iterations for redividing', default=3)
    # Whether to compare with other algorithms
    parser.add_argument('-com', '--com', type=bool, help='Whether to compare with other algorithms', default=1.27)
    parser.add_argument('-SeenBefore', '--SeenBefore', type=list, help='The list of tested instances', default=[])
    parser.add_argument('-paths', '--paths', type=list, help='The pre-search list searched for the s-d', default=[])
    opts = parser.parse_args(args)
    return opts

def gen_ins(opts):
    flag=True
    while flag:
        nodes = list(opts.G_POI.nodes())
        opts.s=random.choice(nodes)
        nodes.remove(opts.s)
        opts.d=random.choice(nodes)
        nodes.append(opts.s)
        opts.SeenBefore.append([opts.s,opts.d])
        paths = find_all_paths(opts.G_T, source=opts.s, target=opts.d)
        if len(paths)!=0:
            flag=False
    shortest_path = nx.shortest_path(opts.G_T, opts.s, opts.d, weight="length")
    opts.req.s = opts.s
    opts.req.d = opts.d
    opts.req.init_paths(shortest_path, opts.G_T, opts.G_B, opts.vehicle)
    return opts,paths
def run(opts):
    G_T,G_B,CS_Set,_=Con_bilayer_Net(opts)
    vehicle = EV(opts)
    req = Re(opts)
    opts.req=req
    opts.vehicle=vehicle
    opts,paths=gen_ins(opts)
    time1=[]
    com_out=[]
    start_time=time.time()
    greedy, Sol = Greedy_E(G_T, G_B, req, CS_Set, paths, [1, 3, 2], vehicle)
    if opts.com:
        ga = GA(30,
                vehicle,
                G_T,
                G_B,
                req,
                CS_Set,
                opts
                )
        end=time.time()
        time1.append(end - start_time)
        if len(Sol) != 0:
            _, fit, *_ = ga.evaluation(Sol, False)
        else:
            fit = [2000]
        greedy = min(fit)
        com_out.append(greedy)
        try:
            start_time = time.time()
            Sol2 = test_frvcp_main(paths, G_T, G_B, req, vehicle)
            end = time.time()
            time1.append(end - start_time)
            if len(Sol2) != 0:
                _, fit, *_ = ga.evaluation(Sol2, False)
                fvcrpy = min(fit)
            else:
                fvcrpy = 2000
            com_out.append(fvcrpy)
        except Exception as e:
            fvcrpy = 10000 
            if len(com_out) < 2:
                com_out.append(fvcrpy)
            print("发生了其他异常:" + str(e))

        start_time = time.time()
        Solution = SCSHT_main(G_T, G_B, req, vehicle)
        end = time.time()
        if Solution is not None:
            _, fit, *_ = ga.evaluation([Solution], False)
        else:
            fit = [2000]
        com_out.append(min(fit))
        time1.append(end - start_time)
        start_time = time.time()
        Solution = RH(G_T, G_B, paths, req, [1, 3, 2], vehicle)
        end = time.time()
        if len(Solution) != 0:
            _, fit, *_ = ga.evaluation(Solution, False)
        else:
            fit = [2000]
        com_out.append(min(fit))
        time1.append(end - start_time)
        start_time = time.time()
        Solution = TOA(paths, G_T, G_B, req, vehicle)
        end = time.time()
        if len(Solution) != 0:
            _, fit, *_ = ga.evaluation(Solution, False)
        else:
            fit = [2000]
        com_out.append(min(fit))
        time1.append(end - start_time)
        two = Single_GA(
            30,
            vehicle,
            G_T,
            G_B,
            req,
            CS_Set,
            opts
        )
        end = time.time()
        com_out.append(two[1])
        time1.append(end - start_time)
        gc.collect()
        zero = []
        isarr = True
        if two[1] >= 1000:
            isarr = False
        if isarr:
            tasks = [
                cluster_GA_ray.remote(
                    vehicle,
                    G_T,
                    G_B,
                    req,
                    CS_Set,
                    opts,
                    5,
                )
                for _ in range(4)
            ]
            results = ray.get(tasks)
            temp = []
            temt = []
            for zero, times in results:
                zero = np.mean(np.array(zero), axis=0)
                temp.extend(list(zero))
                temt.append(times)
            com_out.extend(temp)
            time1.append(sum(temt) / len(temt))
            # 记录结果
            # with open(f"com_out/W/niching_mean_W{num_CS}.csv", "a", newline="") as file:
            #     writer = csv.writer(file)
            #     writer.writerow(com_out)
            # with open(f"time/time_record_mean_W{num_CS}.csv", "a", newline="") as file:
            #     writer = csv.writer(file)
            #     writer.writerow(time1)

if __name__ == "__main__":
    run(get_settings())
