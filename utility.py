import networkx as nx
import math


class Re:
    def __init__(
        self,
        opts,
    ):
        self.s = opts.s
        self.d = opts.d
        self.v = opts.v
        self.g = 9.81
        self.pho = 1.225
        self.aux = opts.aux
        self.t0 = opts.t0
        self.t_l = opts.t_l
        self.pen_factor = opts.pen_factor
        self.W = opts.W
        self.init = opts.init
        self.min = opts.min
        self.max = opts.max
        self.flag = True

    def init_paths(self, path, G_T, G, EV):
        t_min = 0
        E_min = 0
        alpha = self.init
        td_time = []
        t = self.t0
        for j in range(0, len(path) - 1):
            temp = path[j]
            if G_T.nodes[temp]["iscs"] == 1:
                alpha = 100
                t_min += 0.15
            if G_T.has_edge(str(temp), str(path[j + 1])):
                tr, com_E = self.com_E(EV, G_T, G, str(temp), str(path[j + 1]))
                E_min += com_E
                alpha = alpha - com_E
                if alpha > 100:
                    alpha = 100
                td_time.append(tr)
                t = (t + tr) % 24
                if alpha < 0:
                    self.flag = False
                t_min += tr
            else:
                pass
        self.t_min = abs(t_min)
        self.cost_min = abs(E_min)
        self.t_hover = self.init / 10
        self.cost_hover = EV.Q + E_min

    def par_min(self, G, EV):
        cost_min = 0
        t_min = 0
        E_min = 0
        path = nx.shortest_path(G, source=self.s, target=self.d, weight="length")
        for i in range(1, len(path)):
            e = G[path[i - 1]][path[i]]
            P_t = (
                EV.M * self.g * (math.sin(e["angle"]) + EV.Cr * math.cos[e["angle"]])
                + 0.5 * EV.Cd * EV.A * EV.pho * Re.v * Re.v
            ) * Re.v
            E_min += P_t / EV.eff1 + self.aux * EV.P_a
            cost_min += E_min / 0.4
            t_min += e["length"] / Re.v
        self.t_min = t_min
        self.cost_min = cost_min

    def com_E(self, EV, G_T, G_B, s, d):
        t0 = 0
        if G_T.has_edge(s, d):
            attr = G_T.get_edge_data(str(s), str(d))
            E_Set = []
            for k in range(len(attr["path"]) - 1):
                E_Set.append(G_B.get_edge_data(attr["path"][k], attr["path"][k + 1]))
            for e in E_Set:
                # 加速度的单位是km/h2
                # 将m/s换算成km/h
                t_l = float(e.get("length")) / self.v
                if e["status_c"] > 1.4:
                    t_l = t_l / (1 + (e["status_c"] - 1.4))
                t0 += t_l
                # EV.M:kg g:m/s2 v:m/s A:m2; pho:kg/m3
                P_t = (
                    EV.M
                    * (
                        self.g
                        * (
                            math.sin(math.radians(float((e["angle"]))))
                            + EV.Cr * math.cos((math.radians((float(e["angle"])))))
                        )
                    )
                    + 0.5
                    * EV.Cd
                    * EV.A
                    * (self.pho * (273.15 / (e["T"] + 273.15)))
                    * self.v
                    * self.v
                ) * self.v
                if P_t > 0:
                    com_E = (P_t / EV.eta_add + self.aux * EV.P_a) * t_l / 1000
                else:
                    com_E = (P_t / EV.eta_re + self.aux * EV.P_a) * t_l / 1000
            return t0, com_E
        return 10, 10

    def com_f(self, time, cost):
        fit = self.W[0] * time / self.t_min + self.W[1] * cost / self.cost_min
        if fit == 0.5:
            print("time:" + str(time))
            print("cost:" + str(cost))
        return fit


class CS:
    # n为1*3的向量
    def __init__(self, n, f, P, p):
        self.n = n
        self.f = f
        self.P = P
        self.p = p
        self.O = [0, 0, 0, 0]
        for i in range(len(n)):
            if n[i] > 0:
                self.O[i] = i
            else:
                self.O[i] = 0


class EV:
    def __init__(self,opts):
        self.M = opts.M
        self.O = opts.O
        self.A = opts.A
        self.P_a = opts.P
        self.Q = opts.Q
        self.Cd = opts.C_d
        self.Cr = opts.C_r
        self.eff1 = opts.eff1  # 0.997
        self.eff2 = opts.eff2  # 0.808
        self.eff3 = opts.eff3  # 0.153
        self.eta_add = opts.eta_add
        self.eta_re = opts.eta_re

    def nolinear_changing(self, alpha, init, P):
        end = init + alpha
        time = 0
        if end > 0.9:
            time += ((end - 0.9) * self.Q) / (P * self.eff3)
            end = 0.9
        if end > 0.8:
            time += ((end - 0.8) * self.Q) / (P * self.eff2)
            end = 0.8
        time += (end * self.Q) / (P * self.eff1)
        return time
