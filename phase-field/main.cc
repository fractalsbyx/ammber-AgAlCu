// SPDX-FileCopyrightText: © 2025 PRISMS Center at the University of Michigan
// SPDX-License-Identifier: GNU Lesser General Public Version 2.1

#include <deal.II/base/vectorization.h>

#include "custom_pde.h"

#include <ammber/core/temp_dependent_quadratic_system.h>
#include <limits>
#include <prismspf/core/parse_cmd_options.h>
#include <prismspf/core/problem.h>
#include <prismspf/user_inputs/spatial_discretization.h>
#include <prismspf/utilities/logger.h>
#include <prismspf/utilities/utilities.h>

using namespace prismspf;

int
main(int argc, char *argv[])
{
  // Initialize MPI
  prismspf::MPIInitFinalize mpi_init(argc, argv);

  constexpr unsigned int dim       = 3;
  constexpr unsigned int degree    = 1;
  constexpr unsigned int num_comps = 2;
  using number                     = float;
  using system_type                = TemperatureDependentQuadraticSystem<num_comps>;

  std::string system_filename = "system.json";
  std::string prm_filename    = "parameters.prm";
  std::string output_prefix   = "outputs";

  // Grab system input file name
  for (int arg = 1; arg < argc; ++arg)
    {
      if (std::string(argv[arg]) == "-j" && arg + 1 < argc)
        {
          system_filename = argv[++arg];
        }
      if (std::string(argv[arg]) == "-i" && arg + 1 < argc)
        {
          prm_filename = argv[++arg];
        }
      if (std::string(argv[arg]) == "-o" && arg + 1 < argc)
        {
          output_prefix = argv[++arg];
        }
    }

  system_type sys;
  // Fit + phase-field parameters, made by ../combine_system.py
  std::ifstream file(system_filename);
  if (!file.is_open())
    throw std::runtime_error("Could not open system " + system_filename);
  nlohmann::json model_parameters;
  file >> model_parameters;
  sys.from_json(model_parameters);
  Scales scales;
  scales.from_json(model_parameters);
  sys.nondimensionalize(scales);

  std::vector<FieldAttributes> field_attributes = sys.load_fields();
  std::vector<SolveBlock>      solve_blocks     = sys.load_blocks();

  // Set up user inputs
  UserInputParameters<dim>    user_inputs(prm_filename);
  UserConstants<dim>         &user_constants = user_inputs.user_constants;
  SpatialDiscretization<dim> &space          = user_inputs.spatial_discretization;
  TemporalDiscretization     &time           = user_inputs.temporal_discretization;

  // Nondimensionalize the space
  space.rectangular_mesh.size /= scales.length_scale;
  space.rectangular_mesh.lower_bound /= scales.length_scale;
  user_constants.get_double("seed_height") /= scales.length_scale;
  user_constants.get_double("period") /= scales.length_scale;
  // Temperature field: K/m -> K per length unit, m/s -> length units per time unit
  user_constants.get_double("temperature_gradient") *= scales.length_scale;
  user_constants.get_double("pulling_velocity") *=
    scales.time_scale / scales.length_scale;
  // Choose the timestep automatically based on the CFL condition
  const double dx = space.rectangular_mesh.min_dx(space.global_refinement);
  const double stability_factor =
    user_inputs.user_constants.get_double("stability_factor");
  time.dt = stability_factor *
            prismspf::cfl_timestep<dim, degree>(sys.max_gradient_coefficient(), dx);
  Logger::instance() << "Set dt = " << time.dt << "\n";

  // Set up refinement criteria for the order parameters
  const RefinementCriterion op_criterion(RefinementFlags::Value, 0.01, 0.99);
  for (const auto &name : sys.get_order_parameter_names())
    {
      space.refinement_criteria["eta_" + name] = op_criterion;
    }
  Logger::instance() << "Set order parameter refinement criteria\n";

  // Set up the PDE operator and run the problem
  PhaseFieldTools<dim>                        pf_tools;
  CustomPDE<dim, degree, number, system_type> pde_operator(user_inputs, pf_tools, sys);
  Problem<dim, degree, number>                problem(field_attributes,
                                                      solve_blocks,
                                                      user_inputs,
                                                      pf_tools,
                                                      pde_operator);
  problem.solve();

  return 0;
}
