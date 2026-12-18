#define _USE_MATH_DEFINES
#include <iostream>
#include <cstring>
#include <stdexcept>
#include <string>
#include <cmath>
#include <chrono>
#include <algorithm>
#include <iomanip>
#include <limits>

double elapsed_ms(std::chrono::steady_clock::time_point start, std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

struct InputParams {

    int grid_size = 0;
    int n_steps = 0;
    double size[3] = {0, 0, 0};
    double tau = 0.0;
    
    InputParams(const int argc, const char* const*argv) {
        for (int i = 1; i < argc; ++i) {
            if (argv[i][0] == '-' && argv[i][1] == '-' ) {
                const char *param_name = argv[i] + 2;
                if (!strcmp(param_name, "grid-size")) {
                    grid_size = std::stoi(argv[++i]);
                }
                else if (!strcmp(param_name, "n-steps")) {
                    n_steps = std::stoi(argv[++i]);
                }
                else if (!strcmp(param_name, "tau")) {
                    tau = std::stod(argv[++i]);
                }
                else if (!strcmp(param_name, "size")) {
                    size[0] = std::stod(argv[++i]);
                    size[1] = std::stod(argv[++i]);
                    size[2] = std::stod(argv[++i]);
                }
                else if (!strcmp(param_name, "help"))
                    print_help();
                else
                    throw std::invalid_argument(std::string("Unknown argument: ") + param_name);
            } else {
                throw std::invalid_argument("No positional argumnts are allowed");
            }
        }
        validate();
    }

    void validate() {
        if (grid_size <= 0) throw std::invalid_argument("\"grid-size\" must be specified and be positive");
        if (n_steps  <= 0) throw std::invalid_argument("\"n-steps\" must be specified and be positive");
        if (tau  <= 0) throw std::invalid_argument("\"tau\" must be specified and be positive");
        for (auto l: size) {
            if (l <= 0) throw std::invalid_argument("Each length must be positive");
        }
    }

    void print_help() { 
        std::cout << 
        "Parameters:\n"
        "    --grid-size N    - Single axis grid size\n"
        "    --n-steps K      - Number of time steps\n"
        "    --tau DT         - Time step\n"
        "    --size LX LY LZ  - Size of region\n"
        "";
        exit(0);
    }
};


struct Solver {
    const InputParams params;
    static constexpr double pi=M_PI;
    double ***prev_grid;
    double ***cur_grid;
    double ***new_grid;
    double T;

    Solver(const InputParams params): params(params) {};

    double analytical_solution(int x, int y, int z, double t) const {
        const double a = pi * std::sqrt(
            4 / (params.size[0] * params.size[0])
            + 1 / (params.size[1] * params.size[1])
            + 4 / (params.size[2] * params.size[2])
        );
        return std::sin(2.0 * pi / params.size[0] * x * h(0))
             * std::sin(1.0 * pi / params.size[1] * y * h(1) + pi)
             * std::sin(2.0 * pi / params.size[2] * z * h(2) + 2 * pi)
             * std::cos(a * t + pi);
    }

    double phi(int x, int y, int z) const {
        return analytical_solution(x, y, z, 0);
    }

    double h(int coord) const {return params.size[coord] / params.grid_size;}

    double get_value(const double* const* const* grid, int x, int y, int z) const {
        x = (x % params.grid_size + params.grid_size) % params.grid_size;
        z = (z % params.grid_size + params.grid_size) % params.grid_size;
        if (y == 0 || y == params.grid_size) return 0;
        return grid[x][y][z];
    }

    void init(double& u0_time, double& u1_time) {
        const auto start = std::chrono::steady_clock::now();
        prev_grid = new double**[params.grid_size + 1];
        for (int x = 0; x <= params.grid_size; ++x) {
            prev_grid[x] = new double*[params.grid_size + 1];
            for (int y = 0; y <= params.grid_size; ++y) {
                prev_grid[x][y] = new double[params.grid_size + 1];
                for (int z = 0; z <= params.grid_size; ++z) {
                    prev_grid[x][y][z] = phi(x, y, z);
                }
            }
        }
        
        const auto u0_end = std::chrono::steady_clock::now();
        cur_grid = new double**[params.grid_size + 1];
        for (int x = 0; x <= params.grid_size; ++x) {
            cur_grid[x] = new double*[params.grid_size + 1];
            for (int y = 0; y <= params.grid_size; ++y) {
                cur_grid[x][y] = new double[params.grid_size + 1];
                
                for (int z = 0; z <= params.grid_size; ++z) {
                    if (y == 0 || y == params.grid_size) {
                        cur_grid[x][y][z] = 0;
                        continue;
                    }
                    cur_grid[x][y][z] = prev_grid[x][y][z] 
                        + params.tau * params.tau / 2 * laplacian(prev_grid, x, y, z);
                }
            }
        }
        const auto u1_end = std::chrono::steady_clock::now();
        u0_time = elapsed_ms(start, u0_end);
        u1_time = elapsed_ms(u0_end, u1_end);
        T = params.tau;
        new_grid = new double**[params.grid_size + 1];
        for (int x = 0; x <= params.grid_size; ++x) {
            new_grid[x] = new double*[params.grid_size + 1];
            for (int y = 0; y <= params.grid_size; ++y) {
                new_grid[x][y] = new double[params.grid_size + 1];
            }
        }
    }

    double laplacian(const double* const* const* grid, int x, int y, int z) const {
        return (get_value(grid, x - 1, y, z) - 2 * get_value(grid, x, y, z) + get_value(grid, x + 1, y, z)) / (h(0) * h(0))
             + (get_value(grid, x, y - 1, z) - 2 * get_value(grid, x, y, z) + get_value(grid, x, y + 1, z)) / (h(1) * h(1))
             + (get_value(grid, x, y, z - 1) - 2 * get_value(grid, x, y, z) + get_value(grid, x, y, z + 1)) / (h(2) * h(2));
    }

    void step(double& update_time) {
        const auto start = std::chrono::steady_clock::now();
        for (int x = 0; x <= params.grid_size; ++x) {
            for (int y = 0; y <= params.grid_size; ++y) {
                for (int z = 0; z <= params.grid_size; ++z) {
                    if (y == 0 || y == params.grid_size) {
                        new_grid[x][y][z] = 0;
                        continue;
                    }
                    new_grid[x][y][z] = 2 * cur_grid[x][y][z]  - prev_grid[x][y][z] 
                        + params.tau * params.tau * laplacian(cur_grid, x, y, z);
                }
            }
        }
        auto tmp = prev_grid;
        prev_grid = cur_grid;
        cur_grid = new_grid;
        new_grid = tmp;
        T += params.tau;
        update_time += elapsed_ms(start, std::chrono::steady_clock::now());
    }

    void free_grid(double *** grid) {
        for (int x = 0; x <= params.grid_size; ++x) {
            for (int y = 0; y <= params.grid_size; ++y) {
                delete[] grid[x][y];
            }
            delete[] grid[x];
        }
        delete[] grid;
    }

    ~Solver() {
        free_grid(prev_grid);
        free_grid(cur_grid);
        free_grid(new_grid);
    }

    double max_error() const {
        double max_error = 0;
        
        for (int x = 0; x <= params.grid_size; ++x) {
            for (int y = 0; y <= params.grid_size; ++y) {
                for (int z = 0; z <= params.grid_size; ++z) {
                    max_error = std::max(
                        std::fabs(cur_grid[x][y][z] - analytical_solution(x, y, z, T)),
                        max_error
                    );
                }
            }
        }
        return max_error;
    }
};


int main(int argc, char **argv) {
    const auto total_start = std::chrono::steady_clock::now();
    InputParams params(argc, argv);
    double init_time, u0_time, u1_time, error_time, error;
    double solve_time = 0;
    double update_time = 0;
    std::chrono::steady_clock::time_point finalize_start;

    {
        Solver solver(params);
        solver.init(u0_time, u1_time);
        const auto init_end = std::chrono::steady_clock::now();
        init_time = elapsed_ms(total_start, init_end);

        error = solver.max_error();
        error_time = elapsed_ms(init_end, std::chrono::steady_clock::now());
        for (int i = 1; i < params.n_steps; ++i) {
            const auto step_start = std::chrono::steady_clock::now();
            solver.step(update_time);
            const auto step_end = std::chrono::steady_clock::now();

            const double step_error = solver.max_error();
            const auto error_end = std::chrono::steady_clock::now();
            solve_time += elapsed_ms(step_start, step_end);
            error_time += elapsed_ms(step_end, error_end);
            error = std::max(error, step_error);
        }
        finalize_start = std::chrono::steady_clock::now();
    }

    const auto total_end = std::chrono::steady_clock::now();
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10)
              << "{\"max_error\":" << error
              << ",\"timings_ms\":{\"total\":" << elapsed_ms(total_start, total_end)
              << ",\"init\":" << init_time
              << ",\"u0\":" << u0_time
              << ",\"u1\":" << u1_time
              << ",\"solve\":" << solve_time
              << ",\"update\":" << update_time
              << ",\"error\":" << error_time
              << ",\"finalize\":" << elapsed_ms(finalize_start, total_end) << "}}\n";
    return 0;
}
