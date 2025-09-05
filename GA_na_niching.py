import networkx as nx
import numpy as np
import random
import math
import copy
import Levenshtein
from collections import deque
from sklearn.cluster import AgglomerativeClustering
import hashlib


def inc(index1, index2, value1=-float("inf"), value2=-float("inf")):
    if index1 < index2:
        return value1, value2, index1, index2
    else:
        return value2, value1, index2, index1

# calculate the distance between individuals
def dis_pop2(
    pop,
    G,
    popj=None,
    w=[1 / 3, 1 / 3, 1 / 3],
    costList=[],
    timeList=[],
    req=None,
):
    if popj is None:
        popj = pop
        timeListj = timeList
        costListj = costList
        timeListi = timeList
        costListi = costList
        begin = 1
        flag = True
    else:
        flag = False

        begin = 0
        timeListi = timeList[0]
        costListi = costList[0]
        timeListj = timeList[1]
        costListj = costList[1]
    ll = len(pop)
    ll2 = len(popj)
    dis_r = np.zeros((ll, ll2))
    dis_a = np.zeros((ll, ll2))
    dis_o = np.zeros((ll, ll2))
    for i in range(ll):
        for j in range(begin, ll2):
            str1 = pop[i].tostr2(G)
            str2 = popj[j].tostr2(G)
            dis_r[i][j] = (
                Levenshtein.distance(str1, str2)
                / (min(len(str1), len(str2)) * 0.5)
                * w[0]
            )

            dis_a[i][j], dis_o[i][j] = dis_CP2(pop[i], popj[j], G)
            dis_r[i][j] += w[1] * dis_a[i][j] + w[2] * dis_o[i][j]
            if len(w) == 4:
                dis_t = (
                    ((timeListi[i] - timeListj[j]) / (req.t_hover)) ** 2
                    + ((costListi[i] - costListj[j]) / (req.cost_hover)) ** 2
                ) ** 0.5
                dis_r[i][j] += dis_t * w[3]

            if flag:
                begin = i + 2
                dis_r[j][i] = dis_r[i][j]
    return dis_r

# measure the distance between two distinct charge plans
def dis_CP2(pop1, pop2, G):
    dict1 = pop1.get_dictCharge(G)
    dict2 = pop2.get_dictCharge(G)
    dis_o = 0
    dis_a = 0
    intersection = set(dict1.keys()) & set(dict2.keys())
    key_difference = set(dict1.keys()) | set(
        dict2.keys()
    )  # 使用第一个字典的键集合初始化结果集合
    key_difference -= intersection
    for cs in intersection:
        if dict1[cs].alpha == 0 and dict2[cs].alpha == 0:
            continue
        else:
            dis_o += not dict1[cs].opt == dict2[cs].opt
        if dict2[cs].opt == dict1[cs].opt and (
            dict1[cs].opt == 0 or dict2[cs].opt == 3
        ):
            continue
        elif (dict2[cs].opt == 0 and dict1[cs].opt == 3) or (
            dict2[cs].opt == 3 and dict1[cs].opt == 0
        ):
            dis_a += 1
            continue
        dis_a += abs(dict2[cs].alpha - dict1[cs].alpha)
    for cs in key_difference:
        if cs in dict1.keys():
            if dict1[cs].opt == 0:
                continue
            elif dict1[cs].opt == 3:
                dis_a += 1
            elif dict1[cs].alpha != 0:
                dis_o += 1
                dis_a += dict1[cs].alpha
        if cs in dict2.keys():
            if dict2[cs].opt == 0:
                continue
            elif dict2[cs].opt == 3:
                dis_a += 1
            elif dict2[cs].alpha != 0:
                dis_o += 1
                dis_a += dict2[cs].alpha
    return dis_a, dis_o

class chromosome:
    def __init__(self, route, chargeP):
        self.route = route
        self.CP = chargeP

    def __deepcopy__(self, memo):
        # 创建一个新的 MyClass 对象
        new_obj = chromosome(
            copy.deepcopy(self.route, memo), copy.deepcopy(self.CP, memo)
        )
        return new_obj

    def get_dictCharge(self, G):
        dict1 = dict()
        q = 0
        for j in range(len(self.route)):
            temp = self.route[j]
            if G.nodes[temp]["iscs"] == 1:
                dict1[temp] = self.CP[q]
                q += 1
        return dict1

    def tostr(self, G):
        strr = ""
        q = 0
        for j in range(len(self.route)):
            temp = self.route[j]
            if G.nodes[temp]["iscs"] == 1:
                strr += (
                    "("
                    + str(temp)
                    + "|"
                    + "{:.1f}".format(self.CP[q].alpha)
                    + "|"
                    + str(self.CP[q].opt)
                    + ")"
                )
                q += 1
            else:
                strr += "(" + str(temp) + ")"
        return strr

    def tostr1(self, G):
        strr = ""
        q = 0
        for j in range(len(self.route)):
            temp = self.route[j]
            if G.nodes[temp]["iscs"] == 1:
                if self.CP[q].opt == 1 or self.CP[q].opt == 2:
                    strr += (
                        "("
                        + str(temp)
                        + "|"
                        + "{:.2f}".format(self.CP[q].alpha)
                        + "|"
                        + str(self.CP[q].opt)
                        + ")"
                    )
                elif self.CP[q].opt == 3:
                    strr += (
                        "(" + str(temp) + "|" + "1.00" + "|" + str(self.CP[q].opt) + ")"
                    )
                else:
                    strr += (
                        "(" + str(temp) + "|" + "0.00" + "|" + str(self.CP[q].opt) + ")"
                    )
                q += 1
            else:
                strr += "(" + str(temp) + ")"
        return strr

    def tostr2(self, G):
        strr = ""
        for j in range(len(self.route)):
            temp = self.route[j]
            strr += "(" + str(temp) + ")"
        return strr

# regenerate an individual according to the path only.
def gene_bypath(G_T, route, EV, s, d, o=1):
    route = list(route)
    CP = []
    if route[0] != s:
        route.insert(0, s)
    if route[-1] != d:
        route.append(d)
    for i in range(len(route)):
        p = route[i]
        if G_T.nodes[p]["iscs"] == 1:
            opt = G_T.nodes[p]["cs"].O[EV.O[random.randint(0, 3)]]
            if opt == 0:
                alpha = 0.00
            elif opt == 3:
                alpha = 1.00
            else:
                alpha = math.floor(random.random() * 100) / 100
            if o == 1:
                CP.append(
                    gene(
                        opt,
                        alpha,
                    )
                )
            elif o == 0:
                CP.append(gene(opt, 0))
    return chromosome(route, CP)


class gene:
    def __init__(self, opt, alpha):
        self.opt = int(opt)
        self.alpha = alpha
        if alpha == 0:
            self.alpha = 0
        else:
            decimal_part = str(alpha).split(".")[1]
            if len(decimal_part) != 1:
                self.alpha = math.floor(self.alpha * 100) / 100

    def __deepcopy__(self, memo):
        # 创建一个新的 MyClass 对象
        new_obj = gene(copy.deepcopy(self.opt, memo), copy.deepcopy(self.alpha, memo))
        return new_obj

    def __str__(self) -> str:
        return "(" + str(self.opt) + "," + "{.1f}".format(self.alpha) + ")"


class GA:
    def __init__(
        self,
        pop_size,
        EV,
        G_T,
        G_B,
        req,
        CS_Set,
        opts
    ):
        self.pop_size = pop_size
        self.EV = EV
        self.Re = req
        self.pc = opts.pc
        self.pm = opts.pm
        self.G_T = G_T
        self.G_B = G_B
        self.CS_Set = CS_Set
        self.pop = []
        self.first = []
        self.firstValue = []
        self.subpop = []
        self.subsol = []
# The initialization of population
    def init_population(self, all_path, pop_size=None):
        if pop_size is None:
            pop_size = self.pop_size
        Re = self.Re
        EV = self.EV
        G = self.G_T
        self.pop = []
        self.first = []
        self.firstValue = []
        self.all_path = list(all_path)
        self.archive_num = 0
        self.archive_size = 100
        self.dis = np.full((self.archive_size, self.archive_size), np.inf)
        self.archive = []
        self.fit_archive = []
        self.cost_archive = []
        self.time_archive = []
        self.dict_archive = {}
        if len(self.all_path) > pop_size:
            select = random.sample(range(len(self.all_path)), pop_size)
            for i in range(pop_size):
                path = self.all_path[select[i]]
                if random.random() < 0.9:
                    self.pop.append(gene_bypath(G, path, EV, Re.s, Re.d))
                else:
                    self.pop.append(gene_bypath(G, path, EV, Re.s, Re.d, 0))
        else:
            for i in range(len(self.all_path)):
                path = self.all_path[i]
                self.pop.append(gene_bypath(G, path, EV, Re.s, Re.d))
            for i in range(len(self.all_path), pop_size):
                self.pop.append(get_geneRouteRandom(G, EV, Re.s, Re.d))

    def init_pop_sub(self, sub_size, k, all_path, G, EV, Re):
        self.subpop = [[] for i in range(k)]
        self.subsol = [[] for i in range(k)]
        self.subfit = [[] for i in range(k)]
        sample_size = int(min(len(all_path) / 4, sub_size))
        choicelist = list(range(len(all_path)))
        for i in range(k):
            select = random.sample(choicelist, sample_size)
            for k in range(len(select)):
                path = all_path[select[k]]
                self.subpop[i].append(gene_bypath(G, path, EV, Re.s, Re.d))
            if sample_size < sub_size:
                for _ in range(int(sub_size - sample_size)):
                    self.subpop[i].append(get_geneRouteRandom(G, EV, Re.s, Re.d))
            for j in select:
                choicelist.remove(j)

    def segment_match_crossover(self, pop):
        for i in range(len(pop)):
            popi = pop[i]
            if (random.random() < self.pc) & (len(popi.route) > 3):
                lenn = 0
                j = i
                count = 0
                populationList = list(range(len(pop)))
                while (lenn < 3) & (count < 10) & (len(populationList) != 0):
                    populationList.remove(j)
                    if len(populationList) == 0:
                        count = 10
                        break
                    j = random.choice(populationList)
                    lenn = len(pop[j].route)
                    count += 1
                if count == 10:
                    continue
                popj = pop[j]
                isIn = []
                IndexSeq = {}
                popList = list(range(1, len(popi.route) - 1))
                while len(popList) != 0:
                    q = random.choice(popList)
                    popList.remove(q)
                    if pop[i].route[q] in popj.route:
                        isIn.append(q)
                        IndexSeq[q] = popj.route.index(popi.route[q])
                        if len(isIn) == 2:
                            break
                if len(isIn) != 2:
                    continue
                _, _, isIn[0], isIn[1] = inc(isIn[0], isIn[1])
                result = 1
                for x in IndexSeq.keys():
                    result ^= IndexSeq[x] - x
                pre_ll1 = 0
                pre_ll2 = 0
                ll1 = 0
                ll2 = 0
                for k in range(isIn[0]):
                    if self.G_T.nodes[popi.route[k]]["iscs"] == 1:
                        pre_ll1 += 1
                ll1 = pre_ll1
                for k in range(isIn[0], isIn[1]):
                    if self.G_T.nodes[popi.route[k]]["iscs"] == 1:
                        ll1 += 1
                _, _, c1, c2 = inc(IndexSeq[isIn[0]], IndexSeq[isIn[1]])

                for k in range(c1):
                    if self.G_T.nodes[popj.route[k]]["iscs"] == 1:
                        pre_ll2 += 1
                ll2 = pre_ll2
                for k in range(c1, c2):
                    if self.G_T.nodes[popj.route[k]]["iscs"] == 1:
                        ll2 += 1
                if result > 0:
                    off1_route = copy.deepcopy(
                        popi.route[: isIn[0]]
                        + popj.route[c1:c2]
                        + popi.route[isIn[1] :]
                    )
                    off1_CP = copy.deepcopy(
                        popi.CP[:pre_ll1] + popj.CP[pre_ll2:ll2] + popi.CP[ll1:]
                    )
                    off2_route = copy.deepcopy(
                        popj.route[:c1]
                        + popi.route[isIn[0] : isIn[1]]
                        + popj.route[c2:]
                    )
                    off2_CP = copy.deepcopy(
                        popj.CP[:pre_ll2] + popi.CP[pre_ll1:ll1] + popj.CP[ll2:]
                    )
                else:
                    if (c2 == len(popj.route)) | (isIn[1] == len(popi.route)):
                        continue
                    off1_route = copy.deepcopy(
                        popi.route[: isIn[0]]
                        + popj.route[c1:c2][::-1]
                        + popi.route[isIn[1] :]
                    )
                    off1_CP = copy.deepcopy(
                        popi.CP[:pre_ll1] + popj.CP[pre_ll2:ll2][::-1] + popi.CP[ll1:]
                    )
                    off2_route = copy.deepcopy(
                        popj.route[:c1]
                        + popi.route[isIn[0] : isIn[1]][::-1]
                        + popj.route[c2:]
                    )
                    off2_CP = copy.deepcopy(
                        popj.CP[:pre_ll2] + popi.CP[pre_ll1:ll1][::-1] + popj.CP[ll2:]
                    )
                off1 = chromosome(off1_route, off1_CP)
                off2 = chromosome(off2_route, off2_CP)
                pop.append(off1)
                pop.append(off2)
                del off1, off2
        return pop

    

    def strr_pop(self, pop, G):
        strrs = []
        for i in range(len(pop)):
            strr = ""
            q = 0
            for j in range(len(pop[i].route)):
                temp = pop[i].route[j]
                if G.nodes[temp]["iscs"] == 1:
                    strr += (
                        "("
                        + str(temp)
                        + "|"
                        + str(pop[i].CP[q].alpha)
                        + "|"
                        + str(pop[i].CP[q].opt)
                        + ")"
                    )
                    q += 1
                else:
                    strr += "(" + str(temp) + ")"
            strrs.append(strr)
        return strrs

    def pop_div(
        self,
        centers=[],
        k=5,
        add=None,
        w=[1 / 3, 1 / 3, 1 / 3],
        CP_SI=1,
        costList=[],
        timeList=[],
    ):
        self.subpop = [[] for _ in range(k)]
        self.subsol = [[] for _ in range(k)]
        self.subfit = [[] for _ in range(k)]
        self.subcost = [[] for _ in range(k)]
        self.subtime = [[] for _ in range(k)]
        # self.pop.extend(self.first)
        if add is not None:
            for i in add:
                self.pop.extend(i.first)
        dis = dis_pop2(
            self.pop,
            self.G_T,
            w=w,
            costList=costList,
            timeList=timeList,
            req=self.Re,
        )
        # Cluster using hierarchical clustering
        clustering = AgglomerativeClustering(
            n_clusters=k, affinity="precomputed", linkage="average"
        )
        clusters = clustering.fit_predict(dis)
        # Output the clustering result
        for i in range(len(self.pop)):
            self.subpop[clusters[i]].append(self.pop[i])
    # The first crossover operator:
    def point_match_crossover(self, pop):
        if len(pop) > 2:
            for i in range(len(pop)):
                pro = random.random()
                if pro < self.pc:
                    populationList = list(range(len(pop)))
                    populationList.pop(i)
                    p2 = random.choice(populationList)
                    par2 = pop[p2]
                    par1 = pop[i]
                    len1 = len(par1.route)
                    len2 = len(par2.route)
                    pop.append(copy.deepcopy(par1))
                    pop.append(copy.deepcopy(par2))
                    c1 = random.randint(0, len1 - 1)
                    link_point1 = par1.route[c1]
                    c2 = random.randint(0, len2 - 1)
                    link_point2 = par2.route[c2]
                    ll1 = 0
                    ll2 = 0
                    l1 = 0
                    l2 = 0
                    for j in range(c1):
                        if self.G_T.nodes[par1.route[j]]["iscs"] == 1:
                            l1 += 1
                    for j in range(c2):
                        if self.G_T.nodes[par2.route[j]]["iscs"] == 1:
                            l2 += 1
                    for k in range(len1):
                        p = par1.route[k]
                        if self.G_T.nodes[p]["iscs"] == 1:
                            ll1 += 1
                        if nx.has_path(self.G_T, p, link_point2):
                            off_route1 = copy.deepcopy(
                                par1.route[: k + 1] + par2.route[c2:]
                            )
                            off_CP1 = copy.deepcopy(par1.CP[:ll1] + par2.CP[l2:])
                            off_1 = chromosome(off_route1, off_CP1)

                            pop.append(off_1)
                            del off_1
                            break
                    for k in range(len2):
                        p = par2.route[k]
                        if self.G_T.nodes[p]["iscs"] == 1:
                            ll2 += 1
                        if nx.has_path(self.G_T, p, link_point1):
                            off_route2 = copy.deepcopy(
                                par2.route[: k + 1] + par1.route[c1:]
                            )
                            off_CP2 = copy.deepcopy(par2.CP[:ll2] + par1.CP[l1:])
                            off_2 = chromosome(off_route2, off_CP2)
                            pop.append(off_2)
                            del off_2
                            break
                    del par1, par2

        return pop

    def charge_seq_mutation(
        self,
        pop,
    ):
        for i in range(len(pop)):
            if random.random() < self.pm:
                pp = copy.deepcopy(pop[i])
                pop.append(pp)
                popi = pop[i]
                if len(popi.route) < 2:
                    continue
                p_list = list(range(len(popi.route)))
                p1 = random.choice(p_list)
                p_list.remove(p1)
                p2 = random.choice(p_list)
                p1, p2, *_ = inc(p1, p2, p1, p2)
                ll1 = 0
                for k in range(p1):
                    if self.G_T.nodes[popi.route[k]]["iscs"] == 1:
                        ll1 += 1
                ll2 = ll1
                for k in range(p2):
                    if self.G_T.nodes[popi.route[k]]["iscs"] == 1:
                        ll2 += 1
                random.shuffle(popi.CP[ll1:ll2])
                del pp
        return pop

    def selection(
        self,
        pop,
        fit_value,
        size,
        G_T=None,
        cost_list=[],
        time_list=[],
        req=None,
        w=None,
    ):
        size = int(size)
        combined_list = list(zip(fit_value, pop, cost_list, time_list))
        sorted_combined_list = sorted(combined_list, key=lambda x: x[0])
        pop = [item[1] for item in sorted_combined_list]
        fit_value = [item[0] for item in sorted_combined_list]
        cost_list = [item[2] for item in sorted_combined_list]
        time_list = [item[3] for item in sorted_combined_list]
        pop = pop[:size]
        self.first.append(pop[0])
        self.firstValue.append(sorted_combined_list[0][0])
        if fit_value[0] < 1000:
            while self.lock == 0:
                if self.lock == 1:
                    self.add_archive(
                        pop[:8],
                        fit_value[:8],
                        G_T,
                        cost_list=cost_list,
                        time_list=time_list,
                        req=req,
                        w=w,
                    )
        return pop, fit_value

    def charge_config_mutation(self, pop):
        for i in range(len(pop)):
            if random.random() < self.pm:
                temp2 = copy.deepcopy(pop[i])
                if len(pop[i].CP) >= 2:
                    random_int = random.randint(0, len(pop[i].CP) - 1)
                    if temp2.CP[random_int].opt == 1 or temp2.CP[random_int].opt == 2:
                        random_choice = random.randint(1, 2)
                    else:
                        random_choice = 1
                    p = -1
                    for cs in pop[i].route:
                        flag = False
                        if self.G_T.nodes[cs]["iscs"] == 1:
                            p += 1
                            flag = True
                            if p == random_int:
                                break
                    if flag is False:
                        pass

                    if random_choice == 1 and flag:
                        temp2.CP[random_int].opt = self.G_T.nodes[cs]["cs"].O[
                            self.EV.O[random.randint(0, 3)]
                        ]
                        if temp2.CP[random_int].opt == 3:
                            temp2.CP[random_int].alpha = 1.00
                        elif temp2.CP[random_int].opt == 0:
                            temp2.CP[random_int].alpha = 0.00

                    elif random_choice == 2:
                        temp2.CP[random_int].alpha = round(
                            abs(truncated_gauss(0, 0.6)), 2
                        )
                    pop.append(temp2)

        return pop

    def route_seg_mutation(self, pop):
        for i in range(len(pop)):
            if random.random() < self.pm:
                p = copy.deepcopy(pop[i])
                pop.append(p)
                if len(pop[i].route) >= 2:
                    random_int1, random_int2 = random.sample(
                        range(0, len(pop[i].route)), 2
                    )
                    sou, tar, random_int1, random_int2 = inc(
                        random_int1,
                        random_int2,
                        pop[i].route[random_int1],
                        pop[i].route[random_int2],
                    )
                    ll1 = 0
                    for k in range(random_int1):
                        t = pop[i].route[k]
                        if self.G_T.nodes[t]["iscs"] == 1:
                            ll1 += 1
                    ll2 = ll1
                    for k in range(random_int1, random_int2 + 1):
                        if self.G_T.nodes[pop[i].route[k]]["iscs"] == 1:
                            ll2 += 1
                    if nx.has_path(self.G_T, source=str(sou), target=str(tar)):
                        path = list(
                            nx.shortest_path(self.G_T, source=str(sou), target=str(tar))
                        )

                        temp_pop = gene_bypath(
                            self.G_T, path, self.EV, str(sou), str(tar)
                        )

                        temp_pop.route = copy.deepcopy(
                            pop[i].route[:random_int1]
                            + temp_pop.route
                            + pop[i].route[random_int2 + 1 :]
                        )
                        temp_pop.CP = copy.deepcopy(
                            pop[i].CP[:ll1] + temp_pop.CP + pop[i].CP[ll2:]
                        )
                        pop[i] = temp_pop

        return pop

    

  
    def evaluation(self, pop, revise=True):
        G_T = self.G_T
        G_B = self.G_B
        Re = self.Re
        EV = self.EV
        fit = []
        cost_list = []
        time_list = []
        repop = []
        for i in range(len(pop)):
            p = pop[i].route
            if p[0] != Re.s or p[-1] != Re.d:
                fit.append(3000)
                cost_list.append(3000)
                time_list.append(3000)
                flag = False
                continue
            cp = pop[i].CP
            t = Re.t0
            time = 0
            cost = 0
            tl = 0
            penality = 0
            cs_route = []
            alpha = Re.init
            SoCList = []
            ECList = []
            t_lastcs = -1
            q = 0
            flag = True
            for j in range(len(p) - 1):
                tem = p[j]
                s = str(tem)
                d = str(p[j + 1])
                if s == Re.d:
                    pop[i].route = pop[i].route[: j + 1]
                    pop[i].CP = pop[i].CP[: q + 1]
                    break
                SoCList.append(alpha)
                if G_T.has_edge(str(tem), str(p[j + 1])):
                    edge_info = G_T.get_edge_data(str(tem), str(p[j + 1]))
                    if "com_E" in edge_info:
                        com_E = edge_info["com_E"]
                        tr = edge_info["tr"]
                    else:
                        tr, com_E = Re.com_E(EV, G_T, G_B, s, d)
                        G_T[str(tem)][str(p[j + 1])]["com_E"] = com_E
                        G_T[str(tem)][str(p[j + 1])]["tr"] = tr
                    ECList.append(com_E)
                    alpha_d = alpha - com_E
                    time += tr
                    tl += tr
                else:
                    if revise:
                        self.repair([pop[i]])
                        path = nx.shortest_path(G_T, s, Re.d)
                        ll = len(cs_route)
                        replace = gene_bypath(G_T, path, EV, s, Re.d)
                        repop.append(
                            chromosome(
                                pop[i].route[:j] + replace.route,
                                pop[i].CP[:ll] + replace.CP,
                            )
                        )
                    fit.append(1000)
                    time_list.append(1000)
                    cost_list.append(1000)
                    flag = False
                    break
                if G_T.nodes[str(tem)]["iscs"] == 1:
                    if alpha < 0:
                        if len(cs_route) == 0 or pop[i].CP[q - 1].opt == 3:
                            fit.append(1000)
                            time_list.append(1000)
                            cost_list.append(1000)
                            flag = False
                            break
                        else:
                            cs = str(pop[i].route[cs_route[-1]])
                            temp = pop[i].CP[q - 1]
                            cs_index = cs_route[-1]
                            if (
                                (G_T.nodes[cs]["cs"].O[temp.opt] == 0)
                                & (alpha_d < Re.min)
                                & (revise)
                            ):
                                for k in [1, 3, 2]:
                                    temp.opt = G_T.nodes[cs]["cs"].O[k]
                                    if G_T.nodes[cs]["cs"].O[k] != 0:
                                        break
                            if G_T.nodes[cs]["cs"].O[temp.opt] != 0:
                                if (
                                    SoCList[cs_index] / 100 + temp.alpha - alpha / 100
                                ) >= 1:
                                    fit.append(1000 + penality)
                                    time_list.append(1000 + penality)
                                    cost_list.append(1000 + penality)
                                    flag = False
                                    break
                                elif temp.opt != 3:
                                    tc = EV.nolinear_changing(
                                        -alpha / 100,
                                        SoCList[cs_index] / 100 + temp.alpha,
                                        G_T.nodes[cs]["cs"].P[int(temp.opt)],
                                    )
                                    temp.alpha += -alpha / 100
                                    cost += (
                                        tc
                                        * G_T.nodes[cs]["cs"]
                                        .p[int(temp.opt)]
                                        .evaluate(t_lastcs)
                                        * G_T.nodes[cs]["cs"].P[int(temp.opt)]
                                    )
                                    time += tc
                            else:
                                tc = 0.15
                                cost += 40 + (1.5 * (100 - alpha))
                                alpha_d += 100 - alpha
                                time += tc

                    cs_route.append(j)
                    temp = cp[q]
                    t_lastcs = time % 24
                    while (
                        (G_T.nodes[str(tem)]["cs"].O[temp.opt] == 0)
                        & (alpha_d < Re.min)
                        & (revise)
                    ):
                        temp.opt = G_T.nodes[str(tem)]["cs"].O[
                            EV.O[random.randint(1, 3)]
                        ]
                    if tl > Re.t_l:
                        penality += (tl - Re.t_l)/Re.t_l
                    if (temp.opt != 0) & (G_T.nodes[str(tem)]["cs"].O[temp.opt] != 0):
                        tl = 0
                        wait = 0
                        if (
                            G_T.nodes[tem]["cs"].f[int(temp.opt)][int(t)%24]
                            > G_T.nodes[tem]["cs"].n[int(temp.opt)]
                        ):
                            wait += (
                                G_T.nodes[tem]["cs"].f[int(temp.opt)][int(t)%24]
                                - G_T.nodes[tem]["cs"].n[int(temp.opt)]
                            ) * 0.5

                        # 不符合要求时，执行修改
                        if (temp.opt == 1) | (temp.opt == 2):
                            alpha_d += temp.alpha * 100
                            alpha += temp.alpha * 100

                            if (alpha > Re.max) & revise:
                                if ((alpha - Re.max) / 100) < temp.alpha:
                                    pen_inf = math.ceil((alpha - Re.max) / 10) * 10

                                else:
                                    pen_inf = math.floor(temp.alpha * 10) * 10
                                pen_inf = max(temp.alpha * 100, pen_inf)
                                temp.alpha -= pen_inf / 100
                                alpha -= pen_inf
                                alpha_d -= pen_inf
                            if (alpha_d < Re.min) & revise:
                                if (Re.min - alpha_d) / 100 < (1 - alpha / 100):
                                    pen_inf = math.ceil((Re.min - alpha_d) / 10) * 10
                                else:
                                    pen_inf = math.floor((1 - alpha / 100) * 10) * 10
                                temp.alpha += pen_inf / 100
                                alpha += pen_inf
                                alpha_d += pen_inf
                            if alpha_d < Re.min:
                                penality += Re.min - alpha_d
                            if alpha > Re.max:
                                penality += alpha - Re.max
                            if (alpha_d < -1) | (alpha > 101):
                                fit.append(1000 + penality)
                                time_list.append(1000 + penality)
                                cost_list.append(1000 + penality)
                                flag = False
                                break
                            tc = EV.nolinear_changing(
                                temp.alpha,
                                alpha / 100 - temp.alpha,
                                G_T.nodes[tem]["cs"].P[int(temp.opt)],
                            )
                            cost += (
                                tc
                                * G_T.nodes[tem]["cs"].p[int(temp.opt)].evaluate(t)
                                * G_T.nodes[tem]["cs"].P[int(temp.opt)]
                            )
                            alpha = alpha_d

                        else:
                            tc = 0.15
                            cost += 40 + (1.5 * (100 - alpha))
                            alpha_d += 100 - alpha
                        tc += wait
                        t = (time + tc) % 24
                        # tc=充电时间＋等待时间
                        time += tc
                    q += 1
                    alpha = alpha_d
                else:
                    alpha = alpha_d

            if (alpha < 0) & flag:
                if len(cs_route) == 0 or pop[i].CP[q - 1].opt == 3:
                    fit.append(1000)
                    time_list.append(1000)
                    cost_list.append(1000)
                    flag = False
                else:
                    cs = str(pop[i].route[cs_route[-1]])
                    temp = pop[i].CP[-1]
                    j = cs_route[-1]
                    if (
                        (G_T.nodes[cs]["cs"].O[temp.opt] == 0)
                        & (alpha_d < Re.min)
                        & (revise)
                    ):
                        for k in [1, 3, 2]:
                            temp.opt = G_T.nodes[cs]["cs"].O[k]
                            if G_T.nodes[cs]["cs"].O[k] != 0:
                                break
                    if G_T.nodes[cs]["cs"].O[temp.opt] != 0:
                        if (SoCList[j] / 100 + temp.alpha - alpha / 100) >= 1:
                            fit.append(1000 + penality)
                            time_list.append(1000 + penality)
                            cost_list.append(1000 + penality)
                            flag = False
                        elif temp.opt != 3:
                            temp.alpha += -alpha / 100
                            tc = EV.nolinear_changing(
                                -alpha / 100,
                                SoCList[j] / 100 + temp.alpha,
                                G_T.nodes[cs]["cs"].P[int(temp.opt)],
                            )
                            cost += (
                                tc
                                * G_T.nodes[cs]["cs"]
                                .p[int(temp.opt)]
                                .evaluate(t_lastcs)
                                * G_T.nodes[cs]["cs"].P[int(temp.opt)]
                            )
                            time += tc
                        else:
                            tc = 0.15
                            cost += 40 + (1.5 * (100 - alpha))
                            alpha_d += 100 - alpha
                            time += tc
            if flag:
                fiti = Re.com_f(time + min(abs(penality),1), cost + (Re.init - alpha) * 0.8)
                time_list.append(time)
                cost_list.append(cost + (Re.init - alpha) * 0.8)
                fit.append(fiti)
        count = 10
        while (len(repop) != 0) & (count > 0) & (revise):
            repop1, fit_temp, repop, cost_list_1, time_list_1 = self.evaluation(repop)
            pop.extend(repop1)
            fit.extend(fit_temp)
            cost_list.extend(cost_list_1)
            time_list.extend(time_list_1)
            count -= 1
        return pop, fit, repop, cost_list, time_list
    
    def roulette_wheel_selection(
        self,
        population,
        fitness,
        size,
        costlist,
        timelist,
        w,
    ):
        index = np.argsort(np.array(fitness))

        if len(population) != len(fitness):
            pass
        if size > len(population):
            return (population, fitness, costlist, timelist)
        self.firstValue.append(fitness[index[0]])
        self.first.append(population[index[0]])
        fitness = [1 / (fit + 0.001) for fit in fitness]
        total_fitness = sum(fitness)
        fit_new = []
        cost_new = []
        time_new = []
        selection_probs = [fit / total_fitness for fit in fitness]
        selected_individuals = []
        for _ in range(size):
            # 从概率分布中选择一个个体
            selected_index = random.choices(
                range(len(population)), weights=selection_probs
            )[0]
            selected_individual = population[selected_index]
            selected_individuals.append(selected_individual)
            fit_new.append(fitness[selected_index])
            cost_new.append(costlist[selected_index])
            time_new.append(timelist[selected_index])
            # 从选择池中移除已选择的个体
            population.pop(selected_index)
            selection_probs.pop(selected_index)
        del population
        del fitness
        del timelist
        del costlist
        return selected_individuals, fit_new, cost_new, time_new
    

    def detected(self, pp):
        rec = {}
        G = self.G_T
        EV = self.EV
        Re = self.Re
        p = pp.route
        rec[p[0]] = 0
        for i in range(1, len(p)):
            if p[i] in rec:
                dic = []
                ll = 0
                for k in range(i + 1):
                    dic.append(ll)
                    if G.nodes[p[k]]["iscs"] == 1:
                        ll += 1
                pp.route = pp.route[: rec[p[i]]] + pp.route[i:]
                pp.CP = pp.CP[: dic[rec[p[i]]]] + pp.CP[dic[i] :]

                return False, pp
            rec[p[i]] = i
            if G.has_edge(str(p[i - 1]), str(p[i])) is not True:
                if nx.has_path(G, str(p[i - 1]), str(p[i])):
                    path = nx.shortest_path(G, source=str(p[i - 1]), target=str(p[i]))
                    path = gene_bypath(G, path, EV, str(p[i - 1]), str(p[i]))
                    pp.route = p[: i - 1] + path.route[:] + p[i + 1 :]
                    dic = []
                    ll = 0
                    for k in range(i - 1):
                        dic.append(ll)
                        if G.nodes[p[k]]["iscs"] == 1:
                            ll += 1
                    ll2 = ll
                    if G.nodes[p[i]]["iscs"] == 1:
                        ll2 += 1
                    if G.nodes[p[i - 1]]["iscs"] == 1:
                        ll2 += 1
                    pp.CP = pp.CP[:ll] + path.CP[:] + pp.CP[ll2:]

                    return False, pp
                else:
                    for j in range(i, 1, -1):
                        if (nx.has_path(G, str(p[j]), Re.d)) & (
                            nx.has_path(G, Re.s, str(p[j]))
                        ):
                            path1 = nx.shortest_path(G, Re.s, str(p[j]))
                            path1 = gene_bypath(G, path1, EV, Re.s, str(p[j]))
                            path2 = nx.shortest_path(G, str(p[j]), Re.d)
                            path2 = gene_bypath(G, path2, EV, str(p[j]), Re.d)
                            pp.route = path1.route[:-1] + path2.route
                            if G.nodes[p[j]]["iscs"] == 1:
                                pp.CP = path1.CP[:-1] + path2.CP
                            else:
                                pp.CP = path1.CP + path2.CP

                            return False, pp

                    if len(self.all_path) >= 1:
                        choice = random.randint(0, len(self.all_path) - 1)
                        path = self.all_path[choice]
                        path = gene_bypath(G, path, EV, Re.s, Re.d)

                        return True, path
        return True, pp

    def repair(
        self,
        pop,
    ):
        for i in range(len(pop)):
            isLegal, p = self.detected(
                pop[i],
            )
            while isLegal is not True:
                isLegal, p = self.detected(p)
            pop[i] = p
        return pop
    
    def isarr(self, s, d, paths, G_T, G_B, EV, Re, CS_Set):
        paths_max = []
        for path in paths:
            paths_max.append(get_geneRouteMax(G_T, path, s, d))
        paths_max, fitvalue, *_ = self.evaluation(paths_max, G_T, G_B, Re, EV, CS_Set)
        count = sum(1 for i in fitvalue if i < 2000)
        if count > 0:
            return True
        return False

    def add_archive(self, sol, fit, cost_list, time_list, w):
        hash_list = {}
        sol_set = []
        j = 0
        fit_set = []
        cost_set = []
        time_set = []
        for i, s in enumerate(sol):
            md5_hash = hashlib.md5(s.tostr1(self.G_T).encode()).hexdigest()
            if md5_hash not in hash_list and md5_hash not in self.dict_archive:
                hash_list[md5_hash] = j
                sol_set.append(sol[i])
                fit_set.append(fit[i])
                cost_set.append(cost_list[i])
                time_set.append(time_list[i])
                j += 1
        if len(sol_set) == 0:
            return
        if self.archive_num == 0:
            self.lock = 1
            self.archive_num += 1
            self.fit_archive.append(min(fit_set))
            index = fit_set.index(self.fit_archive[-1])
            self.cost_archive.append(cost_set[index])
            self.time_archive.append(time_set[index])
            self.archive.append(copy.deepcopy(sol_set[index]))
            md5_hash = hashlib.md5(sol_set[index].tostr1(self.G_T).encode()).hexdigest()
            self.dict_archive[md5_hash] = 1
            self.lock = 0
            return
        sol_dis2 = dis_pop2(
            sol_set, self.G_T, costList=cost_list, timeList=time_list, req=self.Re, w=w
        )
        sol_dis1 = dis_pop2(
            sol_set,
            self.G_T,
            self.archive,
            costList=[cost_set, self.cost_archive],
            timeList=[time_set, self.time_archive],
            req=self.Re,
            w=w,
        )
        dis_sol = np.concatenate((sol_dis1, sol_dis2), axis=1)
        minn = np.min(dis_sol, axis=1)
        sol_indices = list(np.argsort(minn)[::-1])
        if self.archive_num < self.archive_size:
            self.dis[self.archive_num, : len(sol_dis1[0])] = sol_dis1[sol_indices[0]]
            self.dis[: len(sol_dis1[0]), self.archive_num] = sol_dis1[sol_indices[0]]
            extracted_column = sol_dis2[:, sol_indices[0]]
            sol_dis1 = np.column_stack((sol_dis1, extracted_column))
            self.archive.append(copy.deepcopy(sol_set[sol_indices[0]]))
            self.fit_archive.append(fit_set[sol_indices[0]])
            self.time_archive.append(time_set[sol_indices[0]])
            self.cost_archive.append(cost_set[sol_indices[0]])
            md5_hash = hashlib.md5(
                sol_set[sol_indices[0]].tostr1(self.G_T).encode()
            ).hexdigest()
            self.dict_archive[md5_hash] = 1
            sol_indices.pop(0)
            self.archive_num += 1
        for i in range(len(sol_indices)):
            min_index = np.argmin(self.dis)
            # 计算最小值在展平矩阵中的行索引和列索引
            row_index, col_index = np.unravel_index(min_index, self.dis.shape)
            if minn[sol_indices[i]] < self.dis[row_index][col_index]:
                break

            replace = max([row_index, col_index], key=lambda x: self.fit_archive[x])

            md5_hash = hashlib.md5(
                self.archive[replace].tostr1(self.G_T).encode()
            ).hexdigest()
            if md5_hash in self.dict_archive:
                del self.dict_archive[md5_hash]
            md5_hash = hashlib.md5(
                sol_set[sol_indices[i]].tostr1(self.G_T).encode()
            ).hexdigest()
            self.dict_archive[md5_hash] = 1
            self.archive[replace] = copy.deepcopy(sol_set[sol_indices[i]])
            self.dis[: sol_dis1[sol_indices[i]].shape[0], replace] = sol_dis1[
                sol_indices[i]
            ]

            self.dis[replace, : sol_dis1[sol_indices[i]].shape[0]] = sol_dis1[
                sol_indices[i]
            ]
            self.fit_archive[replace] = fit_set[sol_indices[i]]
            self.time_archive[replace] = time_set[sol_indices[i]]
            self.cost_archive[replace] = cost_set[sol_indices[i]]
            sol_dis1[:, replace] = sol_dis2[:, sol_indices[i]]

    def check_con(self, threshold1, threshold2):
        if len(self.firstValue) <= threshold1:
            return False
        for i in range(1, threshold2 + 1):
            if (abs(self.firstValue[-i] - self.firstValue[-(i + 1)]) > 0.01) & (
                self.firstValue[-i] < 1.6
            ):
                return False
        return True

def get_geneRoute(G, path, EV, s, d):
    temp_pop = []
    if path[0] != s:
        path.insert(0, s)
    if path[-1] != d:
        path.append(d)
    for j in range(len(path)):
        p = path[j]
        if G.nodes[p]["iscs"] == 1:
            opt = G.nodes[p]["cs"].O[EV.O[random.randint(0, 3)]]
            if opt == 0:
                alpha = 0.00
            elif opt == 3:
                alpha = 1.00
            else:
                alpha = round(random.random(), 2)
            temp_pop.append(
                gene(
                    p,
                    opt,
                    alpha,
                )
            )

        else:
            temp_pop.append(gene(p, 0, 0))
    return temp_pop


def get_geneRouteMax(G, path, s, d):
    temp_pop = []
    if path[0] != s:
        path.insert(0, s)
    if path[-1] != d:
        path.append(d)
    for j in range(len(path)):
        p = path[j]
        if G.nodes[p]["iscs"] == 1:
            temp_pop.append(gene(p, 3, 1))
        else:
            temp_pop.append(gene(p, 0, 0))
    return temp_pop


def get_geneRouteRandom(G, EV, s, d):
    CP = []
    route = []
    node_list = list(G.nodes())
    copied_list = deque(node_list)
    temp = copied_list.index(s)
    while (temp != d) & (len(copied_list) != 0):
        route.append(copied_list[temp])
        if G.nodes[copied_list[temp]]["iscs"] == 1:
            opt = G.nodes[copied_list[temp]]["cs"].O[EV.O[random.randint(0, 3)]]
            if opt == 0:
                alpha = 0.00
            elif opt == 3:
                alpha = 1.00
            else:
                alpha = round(random.random(), 2)
            CP.append(
                gene(
                    opt,
                    alpha,
                )
            )
        if copied_list[temp] == d:
            return chromosome(route, CP)
        copied_list.remove(copied_list[temp])
        if len(copied_list) != 0:
            temp = random.randint(0, len(copied_list) - 1)
        else:
            break
    return chromosome(route, CP)


def is_link(G_T, route, p):
    for i in range(len(route)):
        if G_T.has_edge(p, route[i]):
            return i
    return -1


def add_or_sub():
    pro = random.random()
    if pro < 0.2:
        return 1
    elif pro < 0.8:
        return 0
    else:
        return -1


def truncated_gauss(mu, sigma):
    while True:
        value = random.gauss(mu, sigma)
        if 0 <= value <= 1:
            return round(value, 2)


def rotate_rl(lst, num_shifts, dir):
    num_shifts = num_shifts % len(lst)  
    num_shifts = -num_shifts
    rotated = lst[-num_shifts:] + lst[:-num_shifts]
    return rotated
