import torch
import numpy as np

class Configure:
    def __init__(self, config):
        self.cfg = config
        self.cfg = config

        if config.has_option('MODEL', 'num_features'):
            self.num_features = config['MODEL'].getint('num_features')
        else:  self.num_features = 1
        if config.has_option('MODEL', 'hidden_size'):
            self.hidden_size = config['MODEL'].getint('hidden_size')
        else:  self.hidden_size = 32

        if config.has_option('MODEL', 'input_len'):
            self.input_len = config['MODEL'].getint('input_len')
        else: self.input_len = 28
        if config.has_option('MODEL', 'n_predict'):
            self.n_predict = config['MODEL'].getint('n_predict')
        else:  self.n_predict = 12
        if config.has_option('MODEL', 'num_layers'):
            self.num_layers = config['MODEL'].getint('num_layers')
        else: self.num_layers = 1

        if config.has_option('LEARNING', 'lr'):
            self.lr = config['LEARNING'].getfloat('lr')
        else:  self.lr = 0.002
        if config.has_option('LEARNING', 'n_stop'):
            self.n_stop = config['LEARNING'].getint('n_stop')
        else:  self.n_stop = 5
        if config.has_option('LEARNING', 'n_epoches'):
            self.n_epoches = config['LEARNING'].getint('n_epoches')
        else:  self.n_epoches = 50

def get_deviation(ds, scale, model = None):
    """
     Оценивает ошибку: 
     -  Если model = None, то по данным ds и принципу: "завтра как вчера",
     -  Если задана модель, то по предсказанию модели!

     @ds - датасет для оценки ошибки
     @scale - приводит ошибку к естественным единицам (копменсирует нормализацию)
     @model - модель для предсказания результатов
     return список среднеквадаратичных ошибок по числу дней предсказания
    """
    day_len = 4
    def make_delays():
        # По ds определяет, на сколько дней сможем предсказывать!
        # и заполняет список оценки ошибок
        _, p = ds[0]
        pred_len = p.shape[0]
        delay=[]
        for i in range(pred_len//day_len): 
            delay+=[i+1]
        return delay

    delay = make_delays()
    n_count = np.zeros(len(delay))
    sqr = np.zeros(len(delay))

    if not model is None:
        model.eval()

    with torch.no_grad():
        for X, y in ds:
            # получили базовый фрагмент: окончание X размером предсказания и все предсказание
            if model is None:
                x = X[:, 0]
                y = y[:, 0]
            else:
                rshape = y.shape
                pred = model(X)
                x = X.detach()[:, 0]
                """
                Dataset возвращает y в виде [L, Nfeatures]
                Но разные модели возвращают результат как [L*NFeatures] или как [L]
                => Сравнивать нужно y_pred.shape[0] и y_batch.shape[0]
                """
                if pred.shape[0] == y.shape[0]: 
                    y = pred     
                else:
                    y = pred.detach().reshape(rshape) # Если закомментировать, то получим оценку по ds
                    y = y [:, 0]

            # Здесь y или из датасета или предсказано моделью!
            xy = torch.cat((x[-y.shape[0]:],y),0)
            for k in delay:
                j = k*day_len
                for i in range(y.shape[0]-j, y.shape[0]):
                    sqr[j//4-1]+= pow(xy[i]-xy[i+j], 2)
                    n_count[k-1]+=1
    sqr /= n_count
    val = np.sqrt(sqr)*scale
    return val
