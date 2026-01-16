import telebot
from sklearn.neural_network import MLPRegressor
import matplotlib.pyplot as plt
import numpy as np
import uuid
import os

bot = telebot.TeleBot('token')


@bot.message_handler(commands=['start'])
def send_welcome(message):
    bot.send_message(message.from_user.id, 'Введите координаты y: (например, 2 5 6)')
    bot.register_next_step_handler(message, get_y)


def get_y(message):
    try:
        y = list(map(float, message.text.split()))
        x = np.arange(len(y))

        x_train = x.reshape(-1, 1)

        model = MLPRegressor(
            hidden_layer_sizes=(10,),
            max_iter=2000,
            random_state=1)
        model.fit(x_train, y)

        x_future = np.arange(len(y), len(y) + 3).reshape(-1, 1)
        y_future = model.predict(x_future)
        x_full = np.concatenate([x, x_future.flatten()])
        y_full = np.concatenate([y, y_future])
        plt.scatter(x_full, y_full, label='Прогноз нейросети')
        plt.plot(x_full, y_full, label='График нейросети', color='red')
        plt.scatter(x, y, label='Данные пользователя')
        plt.plot(x, y, label='График пользователя', color='green')

        plt.title('График пользователя и нейросеть')
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.legend()

        filename = f"graph_{uuid.uuid4().hex}.png"
        plt.savefig(filename)
        plt.close()

        bot.send_photo(message.chat.id, open(filename, 'rb'))
        os.remove(filename)

        bot.send_message(message.from_user.id, 'Введите новые данные y')
        bot.register_next_step_handler(message, get_y)

    except ValueError:
        bot.send_message(message.from_user.id, 'Ошибка ввода: введите только числа через пробел')



print(1)
bot.polling(none_stop=True)
