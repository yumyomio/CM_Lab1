import sympy as sp

def dichotomy(f_func,a,b,eps):
    low, high = a, b
    # Проверка знаков на границах
    if f_func(low) * f_func(high) > 0:
        return None

    while (high - low) / 2 > eps:
        mid = (low + high) / 2
        if f_func(low) * f_func(mid) < 0:
            high = mid
        else:
            low = mid
    return (low + high) / 2

def hords(f_func,a,b,eps):
    # Метод хорд
    x_curr = a
    x_old = b  # Начальное смещение для первой итерации
    while abs(x_curr - x_old) > eps:
        x_old = x_curr
        fa, fb = f_func(a), f_func(b)
        x_curr = a - fa * (b - a) / (fb - fa)
        if fa * f_func(x_curr) < 0:
            b = x_curr
        else:
            a = x_curr
    return x_curr


def newton(f_sym, x_sym, a, b, eps):
    # Производные
    f_diff1 = sp.diff(f_sym, x_sym, 1)
    f_diff2 = sp.diff(f_sym, x_sym, 2)

    f = lambda val: float(f_sym.subs(x_sym, val))
    df = lambda val: float(f_diff1.subs(x_sym, val))
    d2f = lambda val: float(f_diff2.subs(x_sym, val))

    # Выбор начальной точки x0: f(x0) * f''(x0) > 0
    x0 = a if f(a) * d2f(a) > 0 else b

    while True:
        f_val = f(x0)
        df_val = df(x0)
        if abs(df_val) < 1e-12: break  # Защита от деления на 0

        xn = x0 - f_val / df_val
        if abs(xn - x0) < eps:
            return xn
        x0 = xn
    return x0

def Combine(f_sym, x_sym, a, b, eps):
    f_diff1 = sp.diff(f_sym, x_sym, 1)
    f_diff2=sp.diff(f_sym, x_sym, 2)

    f = lambda val: float(f_sym.subs(x_sym, val))
    df = lambda val: float(f_diff1.subs(x_sym, val))
    d2f = lambda val: float(f_diff2.subs(x_sym, val))

    while abs(b-a)>eps:
        fa=f(a)
        fb=f(b)
        c=a-fa*(b-a)/(fb-fa)
        if f(a)*d2f(a)>0:
            a=a-(fa/df(a))
            b=c
        elif f(b)*d2f(b)>0:
            a=c
            b=b-(fb/df(b))
    return (a+b)/2

def Iteration(f_sym, x_sym,a,b,eps):
    f_diff1=sp.diff(f_sym, x_sym, 1)
    f=lambda val: float(f_sym.subs(x_sym,val))
    df=lambda val: float(f_diff1.subs(x_sym,val))
    M=max(abs(df(a)),abs(df(b)))
    if df(a) < 0:
        M = -M
    x_curr=(a+b)/2
    phy_sym=lambda val: val-f(val)/M
    x_next = phy_sym(x_curr)
    while abs(x_next-x_curr)>eps:
        x_curr=x_next
        x_next=phy_sym(x_curr)
    return x_curr

def Gold(f_sym, x_sym, a, b, eps):
    f=lambda val: float(f_sym.subs(x_sym,val))
    while abs(b-a)>eps:
        x=(a+b)/2
        d=a+(b-a)/1.618
        c=a+(b-a)/(1.618**2)
        if f(a)*f(d)<=0:
            b=d
        else:
            a=c
    return x
def main():
    try:
        # Чтение по формату из ТЗ [cite: 1]
        with open('input.txt', 'r') as file:
            lines = [line.strip() for line in file.readlines()]

        method_num = int(lines[0])
        # Заменяем ^ на ** для SymPy
        expr_str = lines[1].replace('^', '**')
        a, b = map(float, lines[2].split())
        eps = float(lines[3])

        # Подготовка символьных вычислений
        x_sym = sp.symbols('x')
        f_sym = sp.sympify(expr_str)
        f_func = lambda val: float(f_sym.subs(x_sym, val))

        res_x = None

        # Выбор метода [cite: 1]
        if method_num == 1:
            res_x = dichotomy(f_func, a, b, eps)
        elif method_num == 2:
            res_x = hords(f_func, a, b, eps)
        elif method_num == 3:
            res_x = newton(f_sym, x_sym, a, b, eps)
        elif method_num == 4:
            res_x = Combine(f_sym, x_sym, a, b, eps)
        elif method_num == 5:
            res_x = Iteration(f_sym, x_sym, a, b, eps)
        elif method_num == 6:
            res_x = Gold(f_sym, x_sym, a, b, eps)
        if res_x is None:
            print("Корень не найден (возможно, знаки на границах одинаковые)")
            return

        # Запись по формату выходных данных [cite: 1]
        with open('output.txt', 'w') as out:
            out.write(f"{res_x:.10f}\n")      # x*
            out.write(f"{f_func(res_x):.10f}\n") # f(x*)
            out.write(f"{eps}\n")             # eps*

        print("Готово! Результаты в output.txt")

    except Exception as e:
        print(f"Ошибка: {e}")

if __name__ == "__main__":
    main()