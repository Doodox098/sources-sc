#define _USE_MATH_DEFINES
#include <algorithm>
#include <cstddef>
#include <iostream>
#include <cstring>
#include <stdexcept>
#include <string>
#include <cmath>
#include <utility>
#include <vector>
#include <chrono>
#include <iomanip>
#include <limits>
#include <mpi.h>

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


struct Grid {
    std::size_t ny = 0;
    std::size_t nz = 0;
    std::vector<double> values;

    Grid() {}
    Grid(std::size_t nx, std::size_t ny, std::size_t nz)
        : ny(ny), nz(nz) {
        values.resize(nx * ny * nz);
    }

    std::size_t index(std::size_t x, std::size_t y, std::size_t z) const {
        return (x * ny + y) * nz + z;
    }
    
    double get_value(std::size_t x, std::size_t y, std::size_t z) const {
        return values[index(x, y, z)];
    }

    void set_value(std::size_t x, std::size_t y, std::size_t z, double value) {
        values[index(x, y, z)] = value;
    }
};

struct Block {
    int size[3];
    int offset[3];
    int prev[3];
    int next[3];
    MPI_Comm comm;
};

struct BlockSolver {
    const InputParams params;
    const Block block;
    static constexpr double pi=M_PI;
    Grid prev_grid;
    Grid cur_grid;
    Grid new_grid;
    std::vector<double> send_buf;
    std::vector<double> recv_buf;
    double T;
    double u0_time = 0;
    double u1_time = 0;
    double update_time = 0;
    double pack_time = 0;
    double sendrecv_time = 0;
    double unpack_time = 0;

    BlockSolver(const InputParams& params, const Block& block)
        : params(params), block(block) {}

    double analytical_solution(int i, int j, int k, double t) const {
        const int x = block.offset[0] + (i - 1);
        const int y = block.offset[1] + (j - 1);
        const int z = block.offset[2] + (k - 1);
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

    void exchange_face(Grid& grid, int axis, int send_index, int recv_index, int dst, int src, int tag) {
        const double pack_start = MPI_Wtime();
        const int a = (axis + 1) % 3;
        const int b = (axis + 2) % 3;
        const int count = block.size[a] * block.size[b];
        int index[3];

        index[axis] = send_index;
        int pos = 0;
        for (index[a] = 1; index[a] <= block.size[a]; ++index[a]) {
            for (index[b] = 1; index[b] <= block.size[b]; ++index[b])
                send_buf[pos++] = grid.get_value(index[0], index[1], index[2]);
        }

        const double sendrecv_start = MPI_Wtime();
        MPI_Sendrecv(send_buf.data(), count, MPI_DOUBLE, dst, tag,
                     recv_buf.data(), count, MPI_DOUBLE, src, tag,
                     block.comm, MPI_STATUS_IGNORE);

        const double unpack_start = MPI_Wtime();
        index[axis] = recv_index;
        pos = 0;
        for (index[a] = 1; index[a] <= block.size[a]; ++index[a]) {
            for (index[b] = 1; index[b] <= block.size[b]; ++index[b]) {
                const double value = src == MPI_PROC_NULL ? 0.0 : recv_buf[pos];
                grid.set_value(index[0], index[1], index[2], value);
                ++pos;
            }
        }
        const double unpack_end = MPI_Wtime();
        pack_time += sendrecv_start - pack_start;
        sendrecv_time += unpack_start - sendrecv_start;
        unpack_time += unpack_end - unpack_start;
    }

    void exchange_data(Grid& grid) {
        for (int axis = 0; axis < 3; ++axis) {
            const int n = block.size[axis];
            exchange_face(grid, axis, 1, n + 1, block.prev[axis], block.next[axis], 2 * axis);
            exchange_face(grid, axis, n, 0, block.next[axis], block.prev[axis], 2 * axis + 1);
        }
    }

    void init() {
        const int nx = block.size[0], ny = block.size[1], nz = block.size[2];
        const auto buf_size = std::max({std::size_t(nx) * ny, std::size_t(nx) * nz, std::size_t(ny) * nz});
        send_buf.resize(buf_size);
        recv_buf.resize(buf_size);

        const double u0_start = MPI_Wtime();
        prev_grid = Grid(std::size_t(nx) + 2, std::size_t(ny) + 2, std::size_t(nz) + 2);
        for (int x = 1; x <= nx; ++x) {
            for (int y = 1; y <= ny; ++y) {
                for (int z = 1; z <= nz; ++z) {
                    prev_grid.set_value(x, y, z, phi(x, y, z));
                }
            }
        }
        u0_time = MPI_Wtime() - u0_start;
        exchange_data(prev_grid);

        const double u1_start = MPI_Wtime();
        cur_grid = Grid(std::size_t(nx) + 2, std::size_t(ny) + 2, std::size_t(nz) + 2);
        for (int x = 1; x <= nx; ++x) {
            for (int y = 1; y <= ny; ++y) {
                for (int z = 1; z <= nz; ++z) {
                    cur_grid.set_value(x, y, z, prev_grid.get_value(x, y, z) + params.tau * params.tau / 2 * laplacian(prev_grid, x, y, z));
                }
            }
        }
        u1_time = MPI_Wtime() - u1_start;
        T = params.tau;
        new_grid = Grid(std::size_t(nx) + 2, std::size_t(ny) + 2, std::size_t(nz) + 2);
    }

    double laplacian(const Grid& grid, int x, int y, int z) const {
        return (grid.get_value(x - 1, y, z) - 2 * grid.get_value(x, y, z) + grid.get_value(x + 1, y, z)) / (h(0) * h(0))
             + (grid.get_value(x, y - 1, z) - 2 * grid.get_value(x, y, z) + grid.get_value(x, y + 1, z)) / (h(1) * h(1))
             + (grid.get_value(x, y, z - 1) - 2 * grid.get_value(x, y, z) + grid.get_value(x, y, z + 1)) / (h(2) * h(2));
    }

    void step() {
        exchange_data(cur_grid);
        const double update_start = MPI_Wtime();
        #pragma omp parallel for schedule(static)
        for (int x = 1; x <= block.size[0]; ++x) {
            for (int y = 1; y <= block.size[1]; ++y) {
                for (int z = 1; z <= block.size[2]; ++z) {
                    new_grid.set_value(x, y, z, 2 * cur_grid.get_value(x, y, z) - prev_grid.get_value(x, y, z)
                        + params.tau * params.tau * laplacian(cur_grid, x, y, z));
                }
            }
        }
        std::swap(prev_grid, cur_grid);
        std::swap(cur_grid, new_grid);
        T += params.tau;
        update_time += MPI_Wtime() - update_start;
    }

    double max_error() const {
        double max_error = 0;
        #pragma omp parallel for reduction(max:max_error) schedule(static)
        for (int x = 1; x <= block.size[0]; ++x) {
            for (int y = 1; y <= block.size[1]; ++y) {
                for (int z = 1; z <= block.size[2]; ++z) {
                    const double exact = analytical_solution(x, y, z, T);
                    max_error = std::max(max_error, std::fabs(cur_grid.get_value(x, y, z) - exact));
                }
            }
        }
        return max_error;
    }
};

struct ProcessResult {
    enum Field { max_error, init, u0, u1, solve, update, error, pack, sendrecv, unpack, count };
    double values[count] = {};
    double reduce_time = 0;
    std::chrono::steady_clock::time_point finalize_start;
};

void run_process(int argc, char **argv, int rank, std::chrono::steady_clock::time_point total_start, ProcessResult& result) {
    InputParams params(argc, argv);
    int num_processes;
    MPI_Comm_size(MPI_COMM_WORLD, &num_processes);

    int dims[3] = {0, 0, 0};
    MPI_Dims_create(num_processes, 3, dims);
    const int grid[3] = {params.grid_size, params.grid_size - 1, params.grid_size};

    Block block;
    int periods[3] = {1, 0, 1};
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 0, &block.comm);
    int coords[3];
    MPI_Cart_coords(block.comm, rank, 3, coords);
    for (int axis = 0; axis < 3; ++axis) {
        const int base = grid[axis] / dims[axis];
        const int res = grid[axis] % dims[axis];
        block.size[axis] = base + (coords[axis] < res ? 1 : 0);
        block.offset[axis] = coords[axis] * base + std::min(coords[axis], res);
        MPI_Cart_shift(block.comm, axis, 1, &block.prev[axis], &block.next[axis]);
    }
    ++block.offset[1];

    BlockSolver solver(params, block);
    solver.init();
    const double init_time = elapsed_ms(total_start, std::chrono::steady_clock::now());

    double solve_time = 0;
    const double error_start = MPI_Wtime();
    double error = solver.max_error();
    double error_time = MPI_Wtime() - error_start;
    for (int i = 1; i < params.n_steps; ++i) {
        const double step_start = MPI_Wtime();
        solver.step();
        const double step_end = MPI_Wtime();

        const double step_error = solver.max_error();
        const double error_end = MPI_Wtime();
        solve_time += step_end - step_start;
        error_time += error_end - step_end;
        error = std::max(error, step_error);
    }

    result.finalize_start = std::chrono::steady_clock::now();
    const double local[ProcessResult::count] = {
        error, init_time, solver.u0_time * 1000, solver.u1_time * 1000, solve_time * 1000,
        solver.update_time * 1000, error_time * 1000, solver.pack_time * 1000,
        solver.sendrecv_time * 1000, solver.unpack_time * 1000
    };
    const double reduce_start = MPI_Wtime();
    MPI_Reduce(local, result.values, ProcessResult::count, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    result.reduce_time = (MPI_Wtime() - reduce_start) * 1000;
    MPI_Comm_free(&block.comm);
}


int main(int argc, char **argv) {
    const auto total_start = std::chrono::steady_clock::now();
    int threads;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &threads);

    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (threads < MPI_THREAD_FUNNELED) {
        if (rank == 0)
            std::cerr << "Unable to provide required number of threads\n";

        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    ProcessResult result;
    try {
        run_process(argc, argv, rank, total_start, result);
    } catch (const std::exception& e) {
        if (rank == 0)
            std::cerr << e.what() << '\n';

        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    MPI_Finalize();
    const auto total_end = std::chrono::steady_clock::now();
    if (rank == 0) {
        const double* times = result.values;
        std::cout << std::setprecision(std::numeric_limits<double>::max_digits10)
                  << "{\"max_error\":" << times[ProcessResult::max_error]
                  << ",\"timings_ms\":{\"total\":" << elapsed_ms(total_start, total_end)
                  << ",\"init\":" << times[ProcessResult::init]
                  << ",\"u0\":" << times[ProcessResult::u0]
                  << ",\"u1\":" << times[ProcessResult::u1]
                  << ",\"solve\":" << times[ProcessResult::solve]
                  << ",\"update\":" << times[ProcessResult::update]
                  << ",\"error\":" << times[ProcessResult::error]
                  << ",\"finalize\":" << elapsed_ms(result.finalize_start, total_end)
                  << ",\"pack\":" << times[ProcessResult::pack]
                  << ",\"sendrecv\":" << times[ProcessResult::sendrecv]
                  << ",\"unpack\":" << times[ProcessResult::unpack]
                  << ",\"reduce\":" << result.reduce_time << "}}\n";
    }
    return 0;
}
