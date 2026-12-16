// #ifdef USE_GAS
#include "gas-metad.cuh"
#include "gas-nep.cuh"
#include "force/nep.cuh"
#include <climits>
#include <cmath>
#include "gas-neighbor-list.cuh"
#include "model/read_xyz.cuh"
#include <chrono>

namespace{
  std::vector<std::vector<double>> readFileToVector(const std::string& filename) {
    std::ifstream file(filename);  // 打开文件
    if (!file.is_open()) {
        std::cerr << "无法打开文件: " << filename << std::endl;
        throw std::runtime_error("无法打开文件");
    }

    std::vector<std::vector<double>> data;  // 存储每一行的浮点数
    std::string line;

    // 逐行读取文件
    while (std::getline(file, line)) {
        std::stringstream ss(line);
        std::vector<double> row;
        double value;

        // 逐个浮点数读取并存入当前行的vector
        while (ss >> value) {
            row.push_back(value);
        }

        data.push_back(row);  // 将当前行添加到data中
    }

    file.close();  // 关闭文件
    return data;
}


torch::Tensor vectorToTensor(const std::vector<std::vector<double>>& data) {
    // 获取数据的维度
    auto m = data.size();           // 行数
    auto n = data.empty() ? 0 : data[0].size();  // 列数

    // 将二维std::vector平展为一维std::vector
    std::vector<double> flat_data;
    for (const auto& row : data) {
        flat_data.insert(flat_data.end(), row.begin(), row.end());
    }

    // 创建张量 (m, n)，数据类型为 double
    torch::Tensor tensor = torch::from_blob(flat_data.data(), {(long)m, (long)n}, torch::kFloat64);

    return tensor.clone();  // 返回一个副本，确保数据不受外部修改的影响
}

Config load_gas_config_with_defaults(const std::string& cfg_path, int n_atoms)
{
    Config base_config;
    base_config.n_atoms = n_atoms;
    Config effective_config = base_config;

    try {
        effective_config = Config::fromFile(cfg_path, base_config);
        std::cout << "[GAS-Info] GASConfig loaded successfully from " << cfg_path << std::endl;
    } catch (const std::exception& e) {
        // Preserve the optional default file but never silently replace a
        // malformed supplied cutoff with the default neighbor search.
        if (std::ifstream(cfg_path).good()) {
            throw;
        }
        std::cerr << "[GAS-Warn] Failed to load GASConfig from " << cfg_path
                  << ", using defaults. Details: " << e.what() << std::endl;
    }

    const double rc = effective_config.neighbor_rc;
    const int capacity = effective_config.max_neighbors;
    if (!std::isfinite(rc) || rc < 0 || (rc > 0 && (!std::isfinite(float(rc)) || float(rc) <= 0))) {
        throw std::runtime_error("neighbor_rc must be finite and nonnegative");
    }
    if (n_atoms <= 0 || effective_config.n_atoms != n_atoms || capacity < 0 ||
        (rc > 0 && capacity == 0) || capacity > INT_MAX / n_atoms ||
        effective_config.cv_size <= 0 || effective_config.max_cv_nums <= 0 ||
        effective_config.cv_storage_interval <= 0 || effective_config.cv_log_interval <= 0) {
        throw std::runtime_error("Invalid GASMD dimensions, capacity or intervals");
    }
    if (effective_config.cv_log_path.empty()) {
        throw std::runtime_error("GAScfg cv_log_path must not be empty.");
    }

    std::cout << "[GAS-Info] Effective GASConfig:" << std::endl;
    effective_config.print();
    return effective_config;
}

}



// // 定义一个函数来对称化应力张量
// torch::Tensor symmetrizeStressTensor(const torch::Tensor& stressTensor) {
//     TORCH_CHECK(stressTensor.sizes() == std::vector<int64_t>({3, 3}), "Input must be a 3x3 matrix.");
//     torch::Tensor symStressTensor = 0.5 * (stressTensor + stressTensor.transpose(0, 1));
//     return symStressTensor;
// }

// // 定义一个函数来转换应力张量
// torch::Tensor convertStressTensor(const torch::Tensor& stressTensor) {
//     TORCH_CHECK(stressTensor.sizes() == std::vector<int64_t>({3, 3}), "Input must be a 3x3 matrix.");
//     torch::Tensor symmetricStress = torch::empty({6}, stressTensor.options());
//     symmetricStress[0] = stressTensor[0][0]; // σ_xx
//     symmetricStress[1] = stressTensor[1][1]; // σ_yy
//     symmetricStress[2] = stressTensor[2][2]; // σ_zz
//     symmetricStress[3] = stressTensor[1][2]; // σ_yz
//     symmetricStress[4] = stressTensor[0][2]; // σ_xz
//     symmetricStress[5] = stressTensor[0][1]; // σ_xy
//     return symmetricStress;
// }

void TorchMetad::compute_large_box(
  Box& box,
  const GPU_Vector<double>& position_per_atom)
{
  const int BLOCK_SIZE = 64;
  const int N = n_atoms_;
  //N1~N2是要计算的原子的序号
//   const int grid_size = (this->N2_ - this->N1_ - 1) / BLOCK_SIZE + 1;
  const int grid_size = (N - 1) / BLOCK_SIZE + 1;

  const double rc_cell_list = 0.5 * config.neighbor_rc;

  int num_bins[3];
  // Very small positive cutoffs can overflow the int cell indexing.
  double cells = 1.0;
  for (int axis = 0; axis < 3; ++axis) {
    const double bins = std::floor(box.get_volume() / box.get_area(axis) / rc_cell_list);
    cells *= bins > 1.0 ? bins : 1.0;
    if (!std::isfinite(bins) || cells > INT_MAX) {
      throw std::runtime_error("CV cell grid exceeds safe indexing limits");
    }
  }
  box.get_num_bins(rc_cell_list, num_bins);

  find_cell_list(
    rc_cell_list,
    num_bins,
    box,
    position_per_atom,
    this->cell_count,
    this->cell_count_sum,
    this->cell_contents);

  gas_neighbor::find_neighbor_list_large_box<<<grid_size, BLOCK_SIZE>>>(
    config.neighbor_rc,
    config.max_neighbors,
    N,
    num_bins[0],
    num_bins[1],
    num_bins[2],
    box,
    this->cell_count.data(),
    this->cell_count_sum.data(),
    this->cell_contents.data(),
    position_per_atom.data(),
    position_per_atom.data() + N,
    position_per_atom.data() + N * 2,
    this->NN_radial.data(),
    this->NL_radial.data());
    torch::cuda::synchronize();
}

void TorchMetad::get_neighbor_list(Box& box,const GPU_Vector<double>& position_per_atom){
  this->NN_radial.fill(-1);
  this->NL_radial.fill(-1);
  this->compute_large_box(box,position_per_atom);
}
TorchMetad::TorchMetad(int n_atoms):TorchMetad("GASCVModel.pt","GAScfg.yaml",n_atoms){}

TorchMetad::TorchMetad(std::string model_path,std::string cfg_path,int n_atoms){
    this->n_atoms_ = n_atoms;
    // 接受 GASConfig 参数（先默认，再按 YAML 覆盖）
    config = load_gas_config_with_defaults(cfg_path, n_atoms_);
    model_runner = std::make_unique<GASModelRunner>(
      model_path,
      "bias_or_cvonly",
      n_atoms_,
      config.cv_size,
      n_atoms_ * config.max_neighbors,
      config.max_cv_nums);
    std::cout << "[GAS-Info] GASCVModel loaded successfully from " << model_path
              << " (" << model_runner->backend() << " backend)" << std::endl;

    if (config.neighbor_rc > 0.0) {
        cell_count.resize(n_atoms_);
        cell_count_sum.resize(n_atoms_);
        cell_contents.resize(n_atoms_);
        NN_radial.resize(n_atoms_);
        NL_radial.resize(n_atoms_ * config.max_neighbors);
    }

    torch_cv_traj = torch::empty({config.max_cv_nums,config.cv_size}, torch::dtype(torch::kFloat64).device(torch::kCUDA));
    torch_bias_traj = torch::empty({config.max_cv_nums}, torch::dtype(torch::kFloat64).device(torch::kCUDA));
    torch_now_cvs = torch::empty({config.cv_size},  torch::dtype(torch::kFloat64).device(torch::kCUDA));
    torch_delta_cv_save = torch::empty({config.cv_size},  torch::dtype(torch::kFloat64).device(torch::kCUDA));
    torch_bias = torch::empty({},  torch::dtype(torch::kFloat64).device(torch::kCUDA));
    debug_interval = config.debug_interval;

    cpu_b_vector = std::vector<double>(9); // Box
    // gpu_v_vector.resize(6);
    // gpu_v_factor.resize(9);
    torch::cuda::synchronize();

}

TorchMetad::TorchMetad(std::string model_path,std::string cfg_path,std::string gaussian_path,int n_atoms){
    this->n_atoms_ = n_atoms;
    // 接受 GASConfig 参数（先默认，再按 YAML 覆盖）
    config = load_gas_config_with_defaults(cfg_path, n_atoms_);
    model_runner = std::make_unique<GASModelRunner>(
      model_path,
      "bias_or_cvonly",
      n_atoms_,
      config.cv_size,
      n_atoms_ * config.max_neighbors,
      config.max_cv_nums);
    std::cout << "[GAS-Info] GASCVModel loaded successfully from " << model_path
              << " (" << model_runner->backend() << " backend)" << std::endl;

    if (config.neighbor_rc > 0.0) {
        cell_count.resize(n_atoms_);
        cell_count_sum.resize(n_atoms_);
        cell_contents.resize(n_atoms_);
        NN_radial.resize(n_atoms_);
        NL_radial.resize(n_atoms_ * config.max_neighbors);
    }
    
    //读取高斯峰历史
    auto history = readFileToVector(gaussian_path);
    auto torch_history = vectorToTensor(history).to(torch::kCUDA);
    auto torch_bias_history = torch_history.index({torch::indexing::Slice(), 0});
    torch_history = torch_history.index({torch::indexing::Slice(), torch::indexing::Slice(1, torch_history.size(1))});
    int history_num = torch_history.size(0);
    saved_cv_nums = history_num;

    torch_cv_traj = torch::empty({config.max_cv_nums,config.cv_size}, torch::dtype(torch::kFloat64).device(torch::kCUDA));
    torch_bias_traj = torch::empty({config.max_cv_nums}, torch::dtype(torch::kFloat64).device(torch::kCUDA));
    torch_now_cvs = torch::empty({config.cv_size},  torch::dtype(torch::kFloat64).device(torch::kCUDA));
    torch_delta_cv_save = torch::empty({config.cv_size},  torch::dtype(torch::kFloat64).device(torch::kCUDA));
    torch_bias = torch::empty({},  torch::dtype(torch::kFloat64).device(torch::kCUDA));

    debug_interval = config.debug_interval;

    torch_cv_traj.index({torch::indexing::Slice(0,history_num), torch::indexing::Slice()})= torch_history;
    torch_bias_traj.index({torch::indexing::Slice(0,history_num)})= torch_bias_history;
    cpu_b_vector = std::vector<double>(9); // Box
    // gpu_v_vector.resize(6);
    // gpu_v_factor.resize(9);
    torch::cuda::synchronize();

}


torch::Dict<std::string, torch::Tensor> TorchMetad::predict(
    const torch::Dict<std::string, torch::Tensor>& inputs) {
    // try {
        const bool profile_predict = (config.debug_interval != 0);
        std::chrono::high_resolution_clock::time_point t0;
        if (profile_predict) {
          torch::cuda::synchronize();
          t0 = std::chrono::high_resolution_clock::now();
        }
        // 将输入传递给模型
        auto outputs = model_runner->run(inputs);
        if (profile_predict && now_step%debug_interval==0) {
          torch::cuda::synchronize();
          const auto t1 = std::chrono::high_resolution_clock::now();
          const double elapsed_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
          std::cout << "[GAS-Debug] predict() time = " << elapsed_ms
                    << " ms at step " << now_step << std::endl;
        }
        // 要花括号吗？
        // 转换返回值为 torch::Dict
        for (const auto& item : outputs) {
            auto key = item.key();
            auto value = item.value();
            // #ifdef USE_GAS_DEBUG
            if (config.debug_interval!=0){
              if(key.compare("side_array") && key.compare("cv_traj") && key.compare("") && now_step%debug_interval==0){std::cout << "[GAS-Debug] " << key << ": " << value << std::endl;}
            }
            // #endif
        }
        return outputs;
    // } catch (const c10::Error& e) {
    //     std::cerr << "推理失败: " << e.what() << std::endl;
    //     throw;
    // }
}

void TorchMetad::compute(
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& positions,
  GPU_Vector<double>& potentials,
  GPU_Vector<double>& forces,
  GPU_Vector<double>& virial)
{
    compute_impl(box, type, positions, potentials, forces, virial, nullptr);
}

bool gas_after_nep(
  Potential* candidate, const NEP* source, Box& box, const GPU_Vector<int>& type,
  const GPU_Vector<double>& positions, GPU_Vector<double>& potentials,
  GPU_Vector<double>& forces, GPU_Vector<double>& virial)
{
  auto* bias = dynamic_cast<TorchMetad*>(candidate);
  if (!source || !bias) {
    return false;
  }
  bias->compute_impl(box, type, positions, potentials, forces, virial, source);
  return true;
}

// Preserve the strict comparison and double-precision MIC used by the GAS
// cell list. Never expose the physical potential's storage to a model.
static __global__ void filter_nep_for_cv(
  int n, int capacity, int source_capacity, float rc, Box box, const double* r,
  const int* counts, const int* ids, int* out_count, int* out_ids)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const int count = counts[i];
  if (count < 0 || count > source_capacity) {
    out_count[i] = INT_MAX;
    return;
  }
  int emitted = 0;
  for (int k = 0; k < count; ++k) {
    const int j = ids[size_t(k) * n + i];
    if (j < 0 || j >= n || j == i) {
      out_count[i] = INT_MAX;
      return;
    }
    double x = r[j] - r[i];
    double y = r[j + n] - r[i + n];
    double z = r[j + 2 * n] - r[i + 2 * n];
    apply_mic(box, x, y, z);
    if (x * x + y * y + z * z < rc * rc) {
      if (emitted < capacity) {
        out_ids[size_t(emitted) * n + i] = j;
      }
      ++emitted;
    }
  }
  out_count[i] = emitted;
}

torch::Tensor TorchMetad::make_side_array(
  Box& box, const GPU_Vector<double>& positions, const NEP* source)
{
  const int n = n_atoms_;
  EdgeRoute route = EdgeRoute::Independent;
  if (config.neighbor_rc == 0.0) {
    route = EdgeRoute::None;
  } else if (config.reuse_nep_neighbors && source &&
             source->can_supply_cv(box, n, config.neighbor_rc)) {
    route = EdgeRoute::Filter;
  }
  if (route != previous_route) {
    const char* label = route == EdgeRoute::None ? "none" :
                        route == EdgeRoute::Filter ? "NEP-filter" : "independent";
    printf("[GAS-CV] edges=%s rc=%.8g step=%d\n", label, config.neighbor_rc, now_step);
    previous_route = route;
  }

  const auto options = torch::TensorOptions().device(torch::kCUDA);
  if (route == EdgeRoute::None) {
    return torch::empty({0, 2}, options.dtype(torch::kLong));
  }
  if (route == EdgeRoute::Filter) {
    const auto& radial = source->nep_data;
    NL_radial.fill(-1);
    filter_nep_for_cv<<<(n + 127) / 128, 128>>>(
      n, config.max_neighbors, int(radial.NL_radial.size() / n), float(config.neighbor_rc),
      box, positions.data(), radial.NN_radial.data(), radial.NL_radial.data(),
      NN_radial.data(), NL_radial.data());
    if (cudaGetLastError() != cudaSuccess) {
      throw std::runtime_error("GASMD NEP filter launch failed");
    }
  } else {
    get_neighbor_list(box, positions);
  }
  torch::cuda::synchronize();
  const auto counts = torch::from_blob(NN_radial.data(), {n}, options.dtype(torch::kInt));
  const int maximum = counts.max().item<int>();
  if (maximum == INT_MAX) {
    throw std::runtime_error("Invalid NEP neighbor count or atom index");
  }
  if (maximum > config.max_neighbors) {
    throw std::runtime_error("GASMD neighbor list exceeded max_neighbors; increase GAScfg capacity.");
  }
  auto list = torch::from_blob(NL_radial.data(), {n * config.max_neighbors}, options.dtype(torch::kInt));
  return gas_neighbor::to_side_array(list, n);
}

void TorchMetad::compute_impl(
  Box& box, const GPU_Vector<int>& type, const GPU_Vector<double>& positions,
  GPU_Vector<double>& potentials, GPU_Vector<double>& forces, GPU_Vector<double>& virial,
  const NEP* source)
{
    int dynamic_vector_size = positions.size();
    int n_atoms = dynamic_vector_size/3;
    if(n_atoms_!=n_atoms){
        throw std::invalid_argument("n_atoms in GASMD is inconsistent with the one in model.xyz.");
    }
    this->box_to_tri(box);
    auto side_array = make_side_array(box, positions, source);
    //下面的两个量在 gpumd 中为列主序，因此调用transpose
    //保留力和位力的引用，生成坐标和晶格的副本
    torch::Tensor torch_pos = _FromCudaMemory((double*)positions.data(),dynamic_vector_size).detach().clone().reshape({3,-1}).transpose(0,1);
    torch::Tensor torch_force = _FromCudaMemory(forces.data(),dynamic_vector_size).reshape({3,-1}).transpose(0,1);
    torch::Tensor torch_potential =_FromCudaMemory(potentials.data(),n_atoms);

    // cell 相关的量
    // torch::Tensor torch_virial = _FromCudaMemory(gpu_v_vector.data(),6).reshape({-1});//(0 4 8 1 2 5) 顺序
    torch::Tensor torch_virial  = _FromCudaMemory(virial.data(),dynamic_vector_size*3).reshape({9,-1}).transpose(0,1);//(xx yy zz xy xz yz yx zx zy)
    torch::Tensor torch_cell = torch::from_blob(cpu_b_vector.data(), {9}, torch::dtype(torch::kFloat64)).to(torch::kCUDA).reshape({3,3});
    torch::Dict<std::string, torch::Tensor> inputs;

    inputs.insert("positions", torch_pos);
    inputs.insert("cell", torch_cell);
    inputs.insert("side_array",side_array);
    inputs.insert("cv_traj",torch_cv_traj);
    inputs.insert("bias_traj",torch_bias_traj);
    inputs.insert("saved_cv_nums",torch::tensor(saved_cv_nums,torch::TensorOptions().dtype(torch::kInt).device(torch::kCUDA)));
    torch::cuda::synchronize();
    //计算和取出输出
    auto output_dict = this->predict(inputs);
    torch::cuda::synchronize();
    torch_now_cvs = output_dict.at("cv_now");
    const auto& f = output_dict.at("forces");
    const auto& v = output_dict.at("virial");
    const auto& b = output_dict.at("bias");
    if (torch_now_cvs.dim() != 1 || torch_now_cvs.size(0) != config.cv_size ||
        f.dim() != 2 || f.size(0) != n_atoms || f.size(1) != 3 ||
        v.dim() != 1 || v.size(0) != 9 || b.numel() != 1 ||
        f.device() != torch_pos.device() || v.device() != torch_pos.device() ||
        b.device() != torch_pos.device() || torch_now_cvs.device() != torch_pos.device()) {
      throw std::runtime_error("GASMD output shape or device mismatch");
    }
    bool is_opt = output_dict.contains("delta_cv_save");
    bool is_obs = output_dict.contains("cv_obs");
    if (is_opt) {torch_delta_cv_save = output_dict.at("delta_cv_save");} 
    torch_bias = output_dict.at("bias");
    torch_potential+=(torch_bias.unsqueeze(0)/n_atoms);
    torch_force+=output_dict.at("forces");
    mean_bias_force = output_dict.at("forces").norm(2,1).mean().clone().detach();
    auto cell_virial = output_dict.at("virial");//reschedule to xx yy zz xy yz xz yx zx zy
    torch_virial+=(cell_virial.unsqueeze(0)/n_atoms);
    torch::cuda::synchronize();
    if(now_step>0 && now_step%config.cv_storage_interval==0){
      this->appendCVtoTraj(is_opt);
      this->logCV_runtime(gaussian_name);
    }
    if(now_step%config.cv_log_interval==0){
      this->logCV_runtime();
    }
    now_step++;
}

// 将cuda指针用torch视图读取的代码
torch::Tensor TorchMetad::_FromCudaMemory(double* d_array, int size) {
    auto options = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA);
    return torch::from_blob(d_array, {size}, options);
}
//如其名
void TorchMetad::appendCVtoTraj(bool is_opt){
  if(is_opt){
    if(saved_cv_nums==0){
        torch_cv_traj[saved_cv_nums]=torch_now_cvs.clone();
        torch_bias_traj[saved_cv_nums] = torch_bias.clone();
        saved_cv_nums++;
    }
    else if(saved_cv_nums>0 && saved_cv_nums<config.max_cv_nums){
        auto cv_last = torch_cv_traj[saved_cv_nums-1].clone();
        cv_last+=torch_delta_cv_save;
        torch_cv_traj[saved_cv_nums]=cv_last.clone();
        torch_bias_traj[saved_cv_nums] = torch_bias.clone();
        saved_cv_nums++;
        auto cpu_cv_storage = cv_last.to(torch::kCPU).reshape({-1});
        auto cpu_cv_data = cpu_cv_storage.accessor<double, 1>();

        std::cout<<"[GAS-Info] MetaOpt Add ND at  ";
        for (int j = 0; j < cpu_cv_storage.size(0); ++j) {
            std::cout << cpu_cv_data[j];
                if (j < cpu_cv_storage.size(0) - 1) {
                    std::cout << "\t";  // 使用 tab 分隔列
                }
        }
        std::cout<<std::endl;
    }
    else{
        printf("cv_num index out of bounds, may check your code or enlarge your memory set.\n");
    }
  }
  else{
    // normal version
    if(saved_cv_nums<config.max_cv_nums){
        torch_cv_traj[saved_cv_nums]=torch_now_cvs.clone();
        torch_bias_traj[saved_cv_nums] = torch_bias.clone();
        saved_cv_nums++;
    }
    else{
        printf("cv_num index out of bounds, may check your code or enlarge your memory set.\n");
    }
  }
}

void TorchMetad::logCV_runtime(void){
    auto log_cv_tensor = torch::cat({torch_now_cvs,mean_bias_force.unsqueeze(-1)},0);
    torch::Tensor cv_cpu_tensor = log_cv_tensor.to(torch::kCPU);
    torch::Tensor bias_cpu_tensor = this->torch_bias.to(torch::kCPU);
    torch::Tensor cpu_tensor = torch::cat({bias_cpu_tensor.squeeze(0).reshape({-1}),cv_cpu_tensor},0).reshape({-1});

    // 创建一个 TensorAccessor 对象来访问张量数据
    auto tensor_data = cpu_tensor.accessor<double, 1>();
    // 打开文件
    const std::string& log_name = config.cv_log_path;

    std::ofstream file(log_name,std::ios::app);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open CV log file: " + log_name);
    }
    // 写入张量数据
    for (int j = 0; j < cpu_tensor.size(0); ++j) {
                file << tensor_data[j];
                if (j < cpu_tensor.size(0) - 1) {
                    file << "\t\t";  // 使用 tab 分隔列
                }
            }
            file << "\n";  // 换行分隔行

    // 关闭文件
    file.close();
}
void TorchMetad::logCV_runtime(const std::string& path){
    auto log_cv_tensor = torch_now_cvs;
    torch::Tensor cv_cpu_tensor = log_cv_tensor.to(torch::kCPU);
    torch::Tensor bias_cpu_tensor = this->torch_bias.to(torch::kCPU);
    torch::Tensor cpu_tensor = torch::cat({bias_cpu_tensor.squeeze(0).reshape({-1}),cv_cpu_tensor},0).reshape({-1});

    // 创建一个 TensorAccessor 对象来访问张量数据
    auto tensor_data = cpu_tensor.accessor<double, 1>();
    // 打开文件
    const std::string& log_name = path;

    std::ofstream file(log_name,std::ios::app);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open CV log file: " + log_name);
    }
    // 写入张量数据
    for (int j = 0; j < cpu_tensor.size(0); ++j) {
                file << tensor_data[j];
                if (j < cpu_tensor.size(0) - 1) {
                    file << "\t\t";  // 使用 tab 分隔列
                }
            }
            file << "\n";  // 换行分隔行

    // 关闭文件
    file.close();
}



void TorchMetad::box_to_tri(Box& box){
      //   if (box.triclinic == 0) {
      //   cpu_b_vector[0] = box.cpu_h[0];
      //   cpu_b_vector[1] = 0.0;
      //   cpu_b_vector[2] = 0.0;
      //   cpu_b_vector[3] = 0.0;
      //   cpu_b_vector[4] = box.cpu_h[1];
      //   cpu_b_vector[5] = 0.0;
      //   cpu_b_vector[6] = 0.0;
      //   cpu_b_vector[7] = 0.0;
      //   cpu_b_vector[8] = box.cpu_h[2];
      // } else {
        cpu_b_vector[0] = box.cpu_h[0];
        cpu_b_vector[1] = box.cpu_h[3];
        cpu_b_vector[2] = box.cpu_h[6];
        cpu_b_vector[3] = box.cpu_h[1];
        cpu_b_vector[4] = box.cpu_h[4];
        cpu_b_vector[5] = box.cpu_h[7];
        cpu_b_vector[6] = box.cpu_h[2];
        cpu_b_vector[7] = box.cpu_h[5];
        cpu_b_vector[8] = box.cpu_h[8];
      // }
}
// #endif
