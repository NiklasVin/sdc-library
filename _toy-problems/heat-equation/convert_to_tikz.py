from sdc.utils.plotter import Plotter

e_res_plotter = Plotter("output", "heat", "e_res")


e_res_plotter.convert_to_tikz_format("output/tikz/e_res")