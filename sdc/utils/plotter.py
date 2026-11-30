import os
import numbers
from matplotlib import pyplot as plt
import ast


class Plotter():
    def __init__(self, path, problem_name, prefix = "", overwrite=True):
        self.path = path
        self.problem_name = problem_name
        self.prefix = prefix
        self.overwrite = overwrite
        self.option_list = [] # if it should write multiple files
        self.output_string = path
        if self.output_string[-1] != '/':
            self.output_string += '/'
        self.output_string += problem_name + "/" + prefix +"/"
        if not os.path.isdir(self.output_string):
            os.makedirs(self.output_string)

    def plot(self, path, options:list[dict] = [], pyplot_fun = plt.plot):
        files_to_plot = []
        if path[-1] != '/':
            path += '/'
        # plot every file if path is a directory
        if os.path.isdir(path):
            files_to_plot = [f for f in os.listdir(path) if os.path.isfile(path+f) and str.count(f, ".txt", len(f)-4)]
        else:
            files_to_plot = [path]
        
        for f in files_to_plot:
            with open(path+f, "r") as file:
                lines = file.readlines()
                # first line is the style
                style = eval(lines[0])
                xy_dict = {}
                for l in lines[1:]:
                    res = l.split(":")
                    xy_dict[eval(res[0].strip())] = eval(res[1].strip())
                pyplot_fun(list(xy_dict.keys()), list(xy_dict.values()), **style)
        plt.legend()
            

    def save_state(self, x, y, options:list, style:dict = {}):
        """Save state (x,y) under path/problem_name/prefix/options.txt

        Args:
            x (_type_): _description_
            y (_type_): _description_
            options (_type_): _description_
            style (_type_): defines how the saved should look like (only possible for the first save!)
        """
        
        options_list = ""
        for opt in options:
            if isinstance(opt, numbers.Number):
                options_list += f"{opt:.2e}"
            else:
                options_list += opt
        options_list = options_list.replace('.', '_').replace('+', '')
        filename = self.output_string + options_list + ".txt"
        first_write = False
        if not os.path.exists(filename) or self.overwrite or not filename in self.option_list:
            self.write_mode = "w"
            self.option_list.append(filename)
            first_write = True
            self.overwrite = False
        else:
            self.write_mode = "a"
        with open(filename, self.write_mode) as file:
            if first_write: 
                # write the style
                file.write(str(style))
                file.write("\n")
            file.write(str(x) +" : " + str(y) + "\n")
        self.write_mode = "a"
        
    def convert_to_tikz_format(self, output_path: str, abs_val:bool =False):
        for root, _, files in os.walk(self.path):
            # create corresponding output directory
            rel_path = os.path.relpath(root, self.path)
            target_dir = os.path.join(output_path, rel_path)
            os.makedirs(target_dir, exist_ok=True)
            for filename in files:
                if not filename.endswith(".txt"):
                    continue
                input_file = os.path.join(root, filename)
                # write as .dat (or keep .txt if you prefer)
                output_file = os.path.join(
                    target_dir,
                    os.path.splitext(filename)[0] + ".txt"
                )
                with open(input_file, "r") as fin:
                    lines = [l.strip() for l in fin if l.strip()]
                    # first line is the style dictionary
                    style = ast.literal_eval(lines[0])
                    label = style.get("label", "")
                    with open(output_file, "w") as fout:
                        fout.write(f"# label: {label}\n")
                        for line in lines[1:]:
                            x, y = line.split(":")
                            y_s = y.strip()
                            y_s = float(y_s)
                            y_s = abs(y_s) if abs_val else y_s
                            fout.write(f"{x.strip()} {y_s}\n")
        print(f"Converted all files from '{self.path}' to '{output_path}'.")