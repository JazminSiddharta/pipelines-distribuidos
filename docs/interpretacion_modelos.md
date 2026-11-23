# Interpretacion de los modelos

Este documento explica como leer las metricas de cada uno de los tres modelos y
que dicen los resultados reales sobre nuScenes mini (10 escenas, particion por
escena: 6 train, 2 val, 2 test, semilla 42).

## Regresion lineal (Ridge y Lasso)

La regresion lineal predice num_lidar_pts como una combinacion lineal de 8 variables
de entrada (5 numericas y 3 de one-hot de categoria). Se evalua con RMSE y R2. El
RMSE es el error promedio en puntos de lidar (menor es mejor); el R2 indica que
fraccion de la variacion explica el modelo: 1 es perfecto, 0 equivale a predecir
siempre el promedio y un valor negativo es peor que eso. En el conjunto de
referencia la mejor configuracion lineal (Lasso, alpha 10) obtuvo RMSE val 131.18 y
R2 val -0.331. El R2 negativo no indica un error de codigo: num_lidar_pts tiene una
cola muy larga (mediana 4, maximo 10,032 en train contra 1,136 en val), y pocos
objetos cercanos y grandes dominan el error cuadratico. Un modelo lineal no captura
esa relacion. Normalizar las variables casi no cambio nada (EXP-01: RMSE 141.875
contra 141.871).

## MLP (perceptron multicapa)

El MLP resuelve la misma tarea con capas Linear y ReLU, por lo que puede capturar
relaciones no lineales. Se mide con las mismas metricas que el lineal, calculadas en
la escala original del target. Su mejor configuracion en el conjunto de referencia
([128, 64], lr 0.01, 100 epocas) obtuvo RMSE val 60.13 y R2 val 0.720, con RMSE test
55.97 y R2 test 0.862: mucho mejor que el lineal, lo que confirma que la relacion
entre tamano, distancia y puntos de lidar no es lineal. Los resultados dependen de
la configuracion: con solo 5 o 50 epocas y redes pequenas el R2 de validacion
salio cercano a cero o negativo en mis pruebas locales. En EXP-02 (prediccion de
speed) el MLP no supero al lineal y su R2 en prueba fue negativo (-0.178), es decir,
no generaliza a las escenas de prueba.

## CNN (red convolucional)

La CNN clasifica el recorte de un objeto en vehiculo, peaton u otros. Se mide con la
exactitud (porcentaje de recortes bien clasificados) y la matriz de confusion, donde
cada fila es la clase real y cada columna la prediccion; la diagonal son los
aciertos. Con 50 epocas la CNN ligera (8 filtros, 32 px) obtuvo acc_val 0.790 y
acc_test 0.555, y la pesada (16 filtros, 64 px) acc_val 0.822 y acc_test 0.590. Hay
tres cosas que interpretar con cuidado. Primero, la clase "otros" no aparece en el
conjunto de prueba, asi que su fila en la matriz de test es cero. Segundo, las clases
estan desbalanceadas: predecir siempre "vehiculo" daria 390/622 = 0.627 en test, y la
CNN no supera esa linea base. Tercero, la red confunde muchos peatones con
vehiculos (en EXP-03 con 2 capas acierta 13 de 232 peatones, y con 3 capas 54 de
232). Con pocas escenas y una sola semilla no se puede concluir que una arquitectura
sea mejor que otra.

## Conclusion

Las metricas deben leerse junto con la distribucion de los datos. Los R2 bajos del
lineal y las exactitudes modestas de la CNN se explican por la cola larga del target,
el desbalance de clases, la ausencia de "otros" en test y la pequena cantidad de
escenas. Lo que si se verifico es que los tres pipelines son deterministas y
reanudan desde checkpoint con las mismas metricas, por lo que las comparaciones entre
ejecucion secuencial y distribuida son validas.