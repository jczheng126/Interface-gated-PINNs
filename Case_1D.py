import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from pyDOE import lhs
import time
tf.compat.v1.disable_eager_execution()
np.random.seed(1234)
tf.set_random_seed(1234)

class PhysicsInformedNN:
    # Initialize the class
    def __init__(self, X_u_1, X_u_2, u_1, u_2, X_f_1, X_f_2, X_t, layers, layers2, layerM,
                 X_test, u_test, lr=0.001, log_every=10):
        self.log_every = int(log_every)
        self.history = []
        self._header_printed = False
        self.x_u_1 = X_u_1
        self.x_u_2 = X_u_2
        self.u1 = u_1
        self.u2 = u_2
        self.x_f_1 = X_f_1
        self.x_f_2 = X_f_2
        self.x_t = X_t
        self.x_te = X_test
        self.u_te_np = u_test
        self.layerM = layerM
        self.layers = layers
        self.layers2 = layers2
        # Initialize NNs
        self.weightM, self.biaseM = self.initialize_NN(layerM)
        self.weights, self.biases = self.initialize_NN(layers)
        self.weights2, self.biases2 = self.initialize_NN(layers2)
        # tf placeholders and graph
        self.sess = tf.Session(config=tf.ConfigProto(allow_soft_placement=True,
                                                     log_device_placement=False))

        self.x_u1 = tf.placeholder(tf.float32, shape=[None, self.x_u_1.shape[1]])
        self.x_u2 = tf.placeholder(tf.float32, shape=[None, self.x_u_2.shape[1]])
        self.u_1 = tf.placeholder(tf.float32, shape=[None, self.u1.shape[1]])
        self.u_2 = tf.placeholder(tf.float32, shape=[None, self.u2.shape[1]])
        self.x_f_tf1 = tf.placeholder(tf.float32, shape=[None, self.x_f_1.shape[1]])
        self.x_f_tf2 = tf.placeholder(tf.float32, shape=[None, self.x_f_2.shape[1]])
        self.xt = tf.placeholder(tf.float32, shape=[None, self.x_t.shape[1]])
        self.xte = tf.placeholder(tf.float32, shape=[None, self.x_te.shape[1]])
        self.ute = tf.placeholder(tf.float32, shape=[None, self.u_te_np.shape[1]])

        self.u_b1 = self.net_M(self.x_u1) + self.net_u(self.x_u1)
        self.u_b2 = self.net_M(self.x_u2) + self.net_u2(self.x_u2)

        self.u_c1 = self.net_u(self.x_u1)
        self.u_c2 = self.net_u2(self.x_u2)
        self.u_c = self.net_M(self.x_u1)

        self.u_t1 = self.net_u(self.xt) + self.net_M(self.xt)
        self.u_t2 = self.net_u2(self.xt) + self.net_M(self.xt)

        self.u_dt1 = self.net_dt(self.xt) + self.net_dmt(self.xt)
        self.u_dt2 = self.net_dt2(self.xt) + self.net_dmt(self.xt)
        self.f1, self.f2 = self.net_f(self.x_f_tf1, self.x_f_tf2)
        # 固定网格上的数值解（实时误差监控），不进入训练损失。
        self.test_prediction = self.u_pred(self.xte)
        self.rel_solution_error = tf.linalg.norm(self.test_prediction - self.ute) / tf.linalg.norm(tf.abs(self.ute))
        self.ET = self.rel_solution_error

        self.lossb = tf.reduce_mean(tf.square(self.u_b1 - self.u_1)) + tf.reduce_mean(tf.square(self.u_b2 - self.u_2))
        self.lossf = tf.reduce_mean(tf.square(self.f1)) + tf.reduce_mean(tf.square(self.f2))
        self.losst = tf.reduce_mean(tf.square(self.u_t1 - self.u_t2))
        self.lossdt = tf.reduce_mean(tf.square((self.u_dt2 - self.u_dt1) - 1))
        self.loss = self.lossb + self.lossf + self.losst + self.lossdt

        self.LR = lr
        self.optimizer_Adam = tf.train.AdamOptimizer(self.LR)
        self.train_op_Adam = self.optimizer_Adam.minimize(self.loss)

        init = tf.global_variables_initializer()
        self.sess.run(init)

        # 1D只报告训练总损失和固定测试网格上的数值解相对误差。
        self.report_names = ["total_loss", "u_rel_L2"]
        self.report_ops = [self.loss, self.rel_solution_error]

    def initialize_NN(self, layers):
        weights = []
        biases = []
        num_layers = len(layers)
        for l in range(0, num_layers - 1):
            W = self.xavier_init(size=[layers[l], layers[l + 1]])
            b = tf.Variable(tf.zeros([1, layers[l + 1]], dtype=tf.float32), dtype=tf.float32)
            weights.append(W)
            biases.append(b)
        return weights, biases

    def xavier_init(self, size):
        in_dim = size[0]
        out_dim = size[1]
        xavier_stddev = np.sqrt(2 / (in_dim + out_dim))
        return tf.Variable(tf.truncated_normal([in_dim, out_dim], stddev=xavier_stddev), dtype=tf.float32)

    def neural_net(self, X, weights, biases):
        H = X

        H1 = (H - 1 / 3)
        H1 = tf.add(tf.matmul(H1, weights[0]), biases[0])

        Q = tf.add(tf.matmul(H, weights[2]), biases[2])
        W = tf.add(tf.matmul(H, weights[4]), biases[4])
        V = tf.add(tf.matmul(H, weights[6]), biases[6])
        A = tf.multiply(tf.tanh(tf.multiply(Q, W)), V)
        H = tf.tanh(tf.add(tf.matmul(A, weights[7]), biases[7]))
        H = tf.multiply((1 - H), H1) + tf.multiply(H, Q)

        W = weights[-1]
        b = biases[-1]
        Y = tf.add(tf.matmul(H, W), b)
        return Y

    def neural_net2(self, X, weights, biases):
        H = X

        H1 = (H - 1 / 3)
        H1 = tf.add(tf.matmul(H1, weights[0]), biases[0])

        Q = tf.add(tf.matmul(H, weights[2]), biases[2])
        W = tf.add(tf.matmul(H, weights[4]), biases[4])
        V = tf.add(tf.matmul(H, weights[6]), biases[6])
        A = tf.multiply(tf.tanh(tf.multiply(Q, W)), V)
        H = tf.tanh(tf.add(tf.matmul(A, weights[7]), biases[7]))
        H = tf.multiply((1 - H), H1) + tf.multiply(H, Q)

        W = weights[-1]
        b = biases[-1]
        Y = tf.add(tf.matmul(H, W), b)
        return Y

    def neural_Mnet(self, X, weights, biases):
        num_layers = len(weights) + 1
        H = X
        for l in range(0, num_layers - 2):
            W = weights[l]
            b = biases[l]
            H = tf.tanh(tf.add(tf.matmul(H, W), b))
        W = weights[-1]
        b = biases[-1]
        Y = tf.add(tf.matmul(H, W), b)
        return Y

    def net_u(self, x):
        u = self.neural_net(tf.concat([x], 1), self.weights, self.biases)
        return u

    def net_u2(self, x):
        u = self.neural_net2(tf.concat([x], 1), self.weights2, self.biases2)
        return u

    def net_M(self, x):
        u = self.neural_Mnet(tf.concat([x], 1), self.weightM, self.biaseM)
        return u

    def net_f(self, x, y):
        u = self.net_u(x)
        m1 = self.net_M(x)
        u_x = tf.gradients(u, x)[0]
        u_xx = tf.gradients(u_x, x)[0]
        m_x1 = tf.gradients(m1, x)[0]
        m_xx1 = tf.gradients(m_x1, x)[0]
        f = u_xx + m_xx1

        u2 = self.net_u2(y)
        m2 = self.net_M(y)
        u_x2 = tf.gradients(u2, y)[0]
        u_xx2 = tf.gradients(u_x2, y)[0]
        m_x2 = tf.gradients(m2, y)[0]
        m_xx2 = tf.gradients(m_x2, y)[0]
        f2 = u_xx2 + m_xx2
        return f, f2

    def net_dt(self, x):
        u = self.net_u(x)
        u_t = tf.gradients(u, x)[0]
        return u_t

    def net_dt2(self, x):
        u = self.net_u2(x)
        u_t = tf.gradients(u, x)[0]
        return u_t

    def net_dmt(self, x):
        u = self.net_M(x)
        u_t = tf.gradients(u, x)[0]
        return u_t

    def u_pred(self, x):
        """分段网络：x<1/3用mu+uIG1，右侧用mu+uIG2。"""
        return tf.where(x < 1.0 / 3.0, self.net_M(x) + self.net_u(x), self.net_M(x) + self.net_u2(x))


    def callback(self, loss):
        print('Loss:', loss)

    def _print_report_header(self):
        print("=" * 84)
        print("LIVE MONITOR (1D): total_loss on training points; u_rel_L2 on fixed test grid")
        print("  It       | " + " | ".join("{:>13s}".format(n) for n in self.report_names))
        print("-" * 84)
        self._header_printed = True

    def _report(self, it, tf_dict):
        if not self._header_printed:
            self._print_report_header()
        vals = self.sess.run(self.report_ops, tf_dict)
        print("{:10d} | ".format(it) + " | ".join("{:13.5e}".format(v) for v in vals))
        record = {"iteration": int(it)}
        record.update({name: float(v) for name, v in zip(self.report_names, vals)})
        self.history.append(record)
        return vals

    def train(self, nIter, tresh):
        tf_dict = {self.x_u1: self.x_u_1, self.x_u2: self.x_u_2,
                   self.u_1: self.u1, self.u_2: self.u2,
                   self.x_f_tf1: self.x_f_1, self.x_f_tf2: self.x_f_2,
                   self.xt: self.x_t, self.xte: self.x_te, self.ute: self.u_te_np}
        if not self._header_printed:
            self._print_report_header()
        self._report(0, tf_dict)
        for it in range(1, int(nIter) + 1):
            self.sess.run(self.train_op_Adam, tf_dict)
            if (it % self.log_every == 0) or (it == int(nIter)):
                vals = self._report(it, tf_dict)
                if vals[0] < tresh:
                    print("Stop at iteration {}: total_loss {:.5e} < threshold {:.5e}".format(
                        it, vals[0], tresh))
                    break
        return self.history

    def predict(self, X1, X2):
        u_1 = self.sess.run(self.u_b1, {self.x_u1: X1})
        u_2 = self.sess.run(self.u_b2, {self.x_u2: X2})
        return u_1, u_2

    def pred(self, X1, X2):
        u_1 = self.sess.run(self.u_c1, {self.x_u1: X1})
        u_2 = self.sess.run(self.u_c2, {self.x_u2: X2})
        return u_1, u_2

    def predm(self, X1):
        u_1 = self.sess.run(self.u_c, {self.x_u1: X1})
        return u_1

if __name__ == "__main__":
    LR = 0.001
    noise = 0.0
    Opt_Niter = 5000 + 1  # 19300
    Opt_tresh = 2e-32
    LOG_EVERY = 50
    N_F = 150
    N = 10
    layerM = [1] + [16] * 3 + [1]
    layers = ([1] + [N]) * 4 + [N] * 2 + [1]
    layers2 = ([1] + [N]) * 4 + [N] * 2 + [1]

    def u_ext(x):
        utemp = np.where(x < 1 / 3, -2 * x / 3, (x - 1) / 3)
        return utemp

    X_u_1 = np.asarray([0])[:, None]
    X_u_2 = np.asarray([1])[:, None]
    X_t = np.asarray([1/3])[:, None]
    u_1 = u_ext(X_u_1)
    u_2 = u_ext(X_u_2)
    # 精确值
    X_f_train_1 = np.arange(0, 1, 0.001)
    X_test1 = np.arange(0, 1 / 3, 0.001)[:, None]
    X_test2 = np.arange(1 / 3, 1, 0.001)[:, None]

    # 训练点
    Nf = N_F
    X_f_1 = lhs(1, Nf) / 3
    X_f_2 = 2*lhs(1, Nf) / 3 + 1/3
    total_record = []
    # 固定解测试网格（独立于随机训练配点），用于训练期实时相对误差
    X_test_eval = np.concatenate([X_test1, X_test2], axis=0)
    u_test_eval = u_ext(X_test_eval)
    model = PhysicsInformedNN(X_u_1, X_u_2, u_1, u_2, X_f_1, X_f_2, X_t,
                              layers, layers2, layerM, X_test_eval, u_test_eval,
                              lr=LR, log_every=LOG_EVERY)

    start_time = time.time()
    history = model.train(Opt_Niter, Opt_tresh)
    total_record = [(row["iteration"], row["total_loss"]) for row in history]
    elapsed = time.time() - start_time
    print('Training time: %.4f' % (elapsed))

    u_p1, u_p2 = model.predict(X_test1, X_test2)
    u_1, u_2 = model.pred(X_test1, X_test2)
    u = np.concatenate([u_p1, u_p2], axis=0)
    x = np.concatenate([X_test1, X_test2], axis=0)
    u_m = model.predm(x)
    ut = u_ext(x)
    print(np.linalg.norm(u - ut) / np.linalg.norm(ut))

    ######################################################################
    ############################# Plotting ###############################
    ######################################################################

    font = 20
    # fig, ax = plt.subplots()
    # plt.tick_params(axis='y', which='both', labelleft='on', labelright='off')
    # plt.xlabel('$iteration$', fontsize=font)
    # plt.ylabel('$loss \,\, values$', fontsize=font)
    # plt.yscale('log')
    # plt.grid(True)
    # iteration = [total_record[i][0] for i in range(len(total_record))]
    # loss_his = [total_record[i][1] for i in range(len(total_record))]
    # plt.plot(iteration, loss_his, 'gray')
    # plt.tick_params(labelsize=20)
    # fig.set_size_inches(w=11, h=5.5)
    # plt.show()
    # ++++++++++++++++++++++++++++

    # ++++++++++++++++++++++++++++

    fig, ax = plt.subplots()
    plt.locator_params(axis='x', nbins=6)
    plt.locator_params(axis='y', nbins=8)
    plt.xlabel('x', fontsize=font)
    plt.ylabel('u', fontsize=font)
    # plt.ylabel('point-wise error', fontsize=font)
    # plt.yscale('log')
    # plt.axhline(0, linewidth=0.8, linestyle='-', color='gray')
    plt.plot(x, ut, color='b',lw=4)
    plt.plot(x, u, color='m', linestyle='--',lw=4)
    plt.tick_params(labelsize=20)
    plt.legend(["Exact", "IG-PINNs"], fontsize=20, loc=4)
    fig.set_size_inches(w=9, h=4.5)
    plt.show()

    fig, ax = plt.subplots()
    plt.locator_params(axis='x', nbins=6)
    plt.locator_params(axis='y', nbins=8)
    plt.xlabel('$x$', fontsize=font)
    plt.ylabel('$Absolute error$', fontsize=font)
    plt.yscale('log')
    plt.plot(x, np.abs(u-ut), color='m', linestyle='--', lw=4)
    plt.tick_params(labelsize=20)
    # plt.legend(["Exact", "A-PINNs"], fontsize=15)
    fig.set_size_inches(w=9, h=4.5)
    plt.show()
