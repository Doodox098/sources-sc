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
#include <memory>
#include <chrono>
#include <iomanip>
#include <limits>
#include <mpi.h>
#include <cuda_runtime.h>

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


void check_cuda(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

struct CudaEvent {
    cudaEvent_t event;

    CudaEvent() {
        check_cuda(cudaEventCreate(&event));
    }

    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    ~CudaEvent() {
        cudaEventDestroy(event);
    }

    void record() const {
        check_cuda(cudaEventRecord(event, 0));
    }

    double elapsed_to(const CudaEvent& end) const {
        float milliseconds;
        check_cuda(cudaEventElapsedTime(&milliseconds, event, end.event));
        return milliseconds;
    }
};

struct Grid {
    std::size_t ny = 0;
    std::size_t nz = 0;
    std::size_t bytes = 0;
    double* values = nullptr;

    Grid() {}
    Grid(std::size_t nx, std::size_t ny, std::size_t nz)
        : ny(ny), nz(nz), bytes(nx * ny * nz * sizeof(double)) {}

    __host__ __device__ std::size_t index(std::size_t x, std::size_t y, std::size_t z) const {
        return (x * ny + y) * nz + z;
    }

    __host__ __device__ double get_value(std::size_t x, std::size_t y, std::size_t z) const {
        return values[index(x, y, z)];
    }

    __host__ __device__ void set_value(std::size_t x, std::size_t y, std::size_t z, double value) {
        values[index(x, y, z)] = value;
    }
};

struct GPUGrid : Grid {
    std::unique_ptr<double, decltype(&cudaFree)> storage{nullptr, cudaFree};
    GPUGrid() {};
    GPUGrid(std::size_t nx, std::size_t ny, std::size_t nz)
        : Grid(nx, ny, nz) {
        check_cuda(cudaMalloc(&values, bytes));
        storage.reset(values);
    }
};

__host__ __device__ inline double laplacian(const Grid& grid, int x, int y, int z, double hx, double hy, double hz) {
    const double center = grid.get_value(x, y, z);
    return (grid.get_value(x - 1, y, z) - 2 * center + grid.get_value(x + 1, y, z)) / (hx * hx)
         + (grid.get_value(x, y - 1, z) - 2 * center + grid.get_value(x, y + 1, z)) / (hy * hy)
         + (grid.get_value(x, y, z - 1) - 2 * center + grid.get_value(x, y, z + 1)) / (hz * hz);
}

__global__ void update_grid(Grid prev, Grid cur, Grid next,
                            int nx, int ny, int nz, double tau2,
                            double hx, double hy, double hz) {
    const int z = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int y = blockIdx.y * blockDim.y + threadIdx.y + 1;
    const int x = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (x > nx || y > ny || z > nz)
        return;

    next.set_value(x, y, z, 2 * cur.get_value(x, y, z) - prev.get_value(x, y, z) + tau2 * laplacian(cur, x, y, z, hx, hy, hz));
}

struct Block {
    int size[3];
    int offset[3];
    int prev[3];
    int next[3];
    MPI_Comm comm;
};

__host__ __device__ inline double analytical_solution(const InputParams& params, const Block& block,
                                                       int i, int j, int k, double t) {
    const int x = block.offset[0] + (i - 1);
    const int y = block.offset[1] + (j - 1);
    const int z = block.offset[2] + (k - 1);
    const double lx = params.size[0], ly = params.size[1], lz = params.size[2];
    const double hx = lx / params.grid_size, hy = ly / params.grid_size, hz = lz / params.grid_size;
    const double a = M_PI * sqrt(4 / (lx * lx) + 1 / (ly * ly) + 4 / (lz * lz));

    return sin(2.0 * M_PI / lx * x * hx)
         * sin(M_PI / ly * y * hy + M_PI)
         * sin(2.0 * M_PI / lz * z * hz + 2 * M_PI)
         * cos(a * t + M_PI);
}

__global__ void init_grid(Grid grid, InputParams params, Block block) {
    const int z = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int y = blockIdx.y * blockDim.y + threadIdx.y + 1;
    const int x = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (x > block.size[0] || y > block.size[1] || z > block.size[2])
        return;

    grid.set_value(x, y, z, analytical_solution(params, block, x, y, z, 0));
}

__global__ void column_max_errors(Grid cur, Grid errors, InputParams params, Block block, double t) {
    const int z = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int y = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (y > block.size[1] || z > block.size[2])
        return;

    double error = 0;
    for (int x = 1; x <= block.size[0]; ++x) {
        const double exact = analytical_solution(params, block, x, y, z, t);
        error = fmax(error, fabs(cur.get_value(x, y, z) - exact));
    }
    errors.set_value(0, y - 1, z - 1, error);
}

__global__ void reduce_max(const double* values, double* maxima,
                           std::size_t count, std::size_t groups) {
    const std::size_t first = blockIdx.x * blockDim.x + threadIdx.x;
    if (first >= groups)
        return;

    double error = values[first];
    for (std::size_t i = first + groups; i < count; i += groups)
        error = fmax(error, values[i]);
    maxima[first] = error;
}

struct BlockSolver {
    static constexpr std::size_t reduction_width = 32;
    const InputParams params;
    const Block block;
    GPUGrid prev_grid;
    GPUGrid cur_grid;
    GPUGrid new_grid;
    GPUGrid column_errors;
    GPUGrid reduced_errors;
    std::vector<double> send_buf;
    std::vector<double> recv_buf;
    double T;
    double u0_time = 0;
    double u1_time = 0;
    double update_time = 0;
    double pack_time = 0;
    double sendrecv_time = 0;
    double unpack_time = 0;
    double h2d_time = 0;
    double d2h_time = 0;
    double kernel_update_ms = 0;
    double kernel_error_ms = 0;
    double kernel_reduce_ms = 0;
    CudaEvent kernel_start;
    CudaEvent kernel_middle;
    CudaEvent kernel_end;

    BlockSolver(const InputParams& params, const Block& block)
        : params(params), block(block) {}

    double h(int coord) const {return params.size[coord] / params.grid_size;}

    double copy_face(Grid& grid, int axis, int layer, double* buf, bool to_grid) {
        int shape[3] = {block.size[0], block.size[1], block.size[2]};
        int start[3] = {1, 1, 1};
        shape[axis] = 1;
        start[axis] = layer;

        const auto row_bytes = grid.nz * sizeof(double);
        const auto face_bytes = shape[2] * sizeof(double);
        const cudaPitchedPtr grid_ptr{grid.values, row_bytes, row_bytes, grid.ny};
        const cudaPitchedPtr buf_ptr{buf, face_bytes, face_bytes, std::size_t(shape[1])};
        const auto grid_pos = make_cudaPos(start[2] * sizeof(double), start[1], start[0]);
        cudaMemcpy3DParms copy{};
        copy.extent = make_cudaExtent(face_bytes, shape[1], shape[0]);
        copy.kind = cudaMemcpyDefault;
        if (to_grid) {
            copy.srcPtr = buf_ptr;
            copy.dstPtr = grid_ptr;
            copy.dstPos = grid_pos;
        } else {
            copy.srcPtr = grid_ptr;
            copy.srcPos = grid_pos;
            copy.dstPtr = buf_ptr;
        }
        const double copy_start = MPI_Wtime();
        check_cuda(cudaMemcpy3D(&copy));
        return MPI_Wtime() - copy_start;
    }

    void exchange_face(Grid& grid, int axis, int send_index, int recv_index, int dst, int src, int tag, bool on_device) {
        const int a = (axis + 1) % 3;
        const int b = (axis + 2) % 3;
        const int count = block.size[a] * block.size[b];

        double& outgoing_time = on_device ? d2h_time : pack_time;
        double& incoming_time = on_device ? h2d_time : unpack_time;
        if (dst != MPI_PROC_NULL)
            outgoing_time += copy_face(grid, axis, send_index, send_buf.data(), false);
        const double sendrecv_start = MPI_Wtime();
        MPI_Sendrecv(send_buf.data(), count, MPI_DOUBLE, dst, tag,
                     recv_buf.data(), count, MPI_DOUBLE, src, tag,
                     block.comm, MPI_STATUS_IGNORE);
        sendrecv_time += MPI_Wtime() - sendrecv_start;
        if (src == MPI_PROC_NULL)
            std::fill_n(recv_buf.data(), count, 0.0);
        incoming_time += copy_face(grid, axis, recv_index, recv_buf.data(), true);
    }

    void exchange_data(Grid& grid, bool on_device) {
        for (int axis = 0; axis < 3; ++axis) {
            const int n = block.size[axis];
            exchange_face(grid, axis, 1, n + 1, block.prev[axis], block.next[axis], 2 * axis, on_device);
            exchange_face(grid, axis, n, 0, block.next[axis], block.prev[axis], 2 * axis + 1, on_device);
        }
    }

    void init() {
        const int nx = block.size[0], ny = block.size[1], nz = block.size[2];
        const auto buf_size = std::max({std::size_t(nx) * ny, std::size_t(nx) * nz, std::size_t(ny) * nz});
        send_buf.resize(buf_size);
        recv_buf.resize(buf_size);


        prev_grid = GPUGrid(std::size_t(nx) + 2, std::size_t(ny) + 2, std::size_t(nz) + 2);
        cur_grid = GPUGrid(std::size_t(nx) + 2, std::size_t(ny) + 2, std::size_t(nz) + 2);
        new_grid = GPUGrid(std::size_t(nx) + 2, std::size_t(ny) + 2, std::size_t(nz) + 2);

        const dim3 threads(32, 4, 1);
        const dim3 blocks((std::max(nz, 1) + threads.x - 1) / threads.x,
                          (std::max(ny, 1) + threads.y - 1) / threads.y, std::max(nx, 1));
        const double u0_start = MPI_Wtime();
        init_grid<<<blocks, threads>>>(prev_grid, params, block);
        check_cuda(cudaGetLastError());
        check_cuda(cudaDeviceSynchronize());
        u0_time = MPI_Wtime() - u0_start;
        exchange_data(prev_grid, true);

        const double u1_start = MPI_Wtime();
        update_grid<<<blocks, threads>>>(prev_grid, prev_grid, cur_grid, nx, ny, nz,
                                         params.tau * params.tau / 2, h(0), h(1), h(2));
        check_cuda(cudaGetLastError());
        check_cuda(cudaDeviceSynchronize());
        u1_time = MPI_Wtime() - u1_start;

        column_errors = GPUGrid(1, ny, nz);
        const std::size_t count = std::size_t(ny) * nz;
        reduced_errors = GPUGrid(1, 1, (count + reduction_width - 1) / reduction_width);
        T = params.tau;
    }

    void step() {
        exchange_data(cur_grid, true);
        const double update_start = MPI_Wtime();
        const int nx = block.size[0], ny = block.size[1], nz = block.size[2];
        const dim3 threads(32, 4, 1);
        const dim3 blocks((nz + threads.x - 1) / threads.x, (ny + threads.y - 1) / threads.y, nx);
        kernel_start.record();
        update_grid<<<blocks, threads>>>(prev_grid, cur_grid, new_grid, nx, ny, nz,
                                         params.tau * params.tau, h(0), h(1), h(2));
        check_cuda(cudaGetLastError());
        kernel_end.record();
        check_cuda(cudaDeviceSynchronize());
        std::swap(prev_grid, cur_grid);
        std::swap(cur_grid, new_grid);
        T += params.tau;
        update_time += MPI_Wtime() - update_start;
        kernel_update_ms += kernel_start.elapsed_to(kernel_end);
    }

    double max_error() {
        const int ny = block.size[1], nz = block.size[2];
        if (ny == 0 || nz == 0)
            return 0;

        const dim3 threads(32, 4);
        const dim3 blocks((nz + threads.x - 1) / threads.x, (ny + threads.y - 1) / threads.y);
        kernel_start.record();
        column_max_errors<<<blocks, threads>>>(cur_grid, column_errors, params, block, T);
        check_cuda(cudaGetLastError());
        kernel_middle.record();

        const std::size_t columns = std::size_t(ny) * nz;
        std::size_t count = columns;
        double* src = column_errors.values;
        double* dst = reduced_errors.values;
        const int reduce_threads = 256;
        while (count > 1) {
            const std::size_t groups = (count + reduction_width - 1) / reduction_width;
            const std::size_t reduce_blocks = (groups + reduce_threads - 1) / reduce_threads;
            reduce_max<<<reduce_blocks, reduce_threads>>>(src, dst, count, groups);
            check_cuda(cudaGetLastError());
            count = groups;
            std::swap(src, dst);
        }
        kernel_end.record();
        check_cuda(cudaEventSynchronize(kernel_end.event));
        double error;
        const double copy_start = MPI_Wtime();
        check_cuda(cudaMemcpy(&error, src, sizeof(error), cudaMemcpyDeviceToHost));
        d2h_time += MPI_Wtime() - copy_start;
        kernel_error_ms += kernel_start.elapsed_to(kernel_middle);
        if (columns > 1)
            kernel_reduce_ms += kernel_middle.elapsed_to(kernel_end);
        return error;
    }
};

struct ProcessResult {
    enum Field {
        max_error, init, u0, u1, solve, update, error, pack, sendrecv, unpack,
        h2d, d2h, kernel_update, kernel_error, kernel_reduce, barrier, count
    };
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
    double barrier_time = 0;
    const double error_start = MPI_Wtime();
    double error = solver.max_error();
    double error_time = MPI_Wtime() - error_start;
    for (int i = 1; i < params.n_steps; ++i) {
        const double barrier_start = MPI_Wtime();
        MPI_Barrier(block.comm);
        const double step_start = MPI_Wtime();
        solver.step();
        const double step_end = MPI_Wtime();

        const double step_error = solver.max_error();
        const double error_end = MPI_Wtime();
        barrier_time += step_start - barrier_start;
        solve_time += step_end - step_start;
        error_time += error_end - step_end;
        error = std::max(error, step_error);
    }

    result.finalize_start = std::chrono::steady_clock::now();
    const double local[ProcessResult::count] = {
        error, init_time, solver.u0_time * 1000, solver.u1_time * 1000, solve_time * 1000,
        solver.update_time * 1000, error_time * 1000, solver.pack_time * 1000,
        solver.sendrecv_time * 1000, solver.unpack_time * 1000,
        solver.h2d_time * 1000, solver.d2h_time * 1000, solver.kernel_update_ms,
        solver.kernel_error_ms, solver.kernel_reduce_ms, barrier_time * 1000
    };
    const double reduce_start = MPI_Wtime();
    MPI_Reduce(local, result.values, ProcessResult::count, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    result.reduce_time = (MPI_Wtime() - reduce_start) * 1000;
    MPI_Comm_free(&block.comm);
}


int main(int argc, char **argv) {
    const auto total_start = std::chrono::steady_clock::now();
    MPI_Init(&argc, &argv);

    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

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
                  << ",\"h2d\":" << times[ProcessResult::h2d]
                  << ",\"d2h\":" << times[ProcessResult::d2h]
                  << ",\"kernel_update\":" << times[ProcessResult::kernel_update]
                  << ",\"kernel_error\":" << times[ProcessResult::kernel_error]
                  << ",\"kernel_reduce\":" << times[ProcessResult::kernel_reduce]
                  << ",\"barrier\":" << times[ProcessResult::barrier]
                  << ",\"reduce\":" << result.reduce_time << "}}\n";
    }
    return 0;
}
