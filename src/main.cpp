#include <iostream>
#include <vector>
#include <array>
#include <random>
#include <mpi.h>
#include <cmath>
#include <algorithm>
#include <cstdlib>

struct FinalEnergies {
  double potential;
  double kinetic;
  double total;
};

// struct for tracking and outputing timing data for each component
struct TimingData {
  double position_update;
  double local_force;
  double cross_rank;
  double kinetic;
  double velocity_update;
  double reductions;
};

class MDSimulationMPI {
public:
  MDSimulationMPI(double box_size_in, int nparticles_global_in, MPI_Comm comm_in);
  FinalEnergies run(int nsteps, double dt, TimingData& timings, bool print_per_iteration = false);

private:
  MPI_Comm comm;                 // MPI communicator
  double cutoff;                 // Cutoff radius for Lennard-Jones potential
  double cutoff2;                // Square of the cutoff radius
  double lj_potential_at_cutoff; // Value of the Lennard-Jones potential at the cutoff
  double box_size;               // Length of each side of the periodic simulation cell, which is cubic.
  int nparticles_global;         // Total number of particles in the simulation
  int nparticles_local;          // Number of particles owned by this rank
  int global_start_index;        // First global particle index owned by this rank
  int rank;                      // Rank of this process
  int size;                      // Total number of ranks

  std::vector<std::array<double, 3>> local_positions;   // Positions of this rank's particles
  std::vector<std::array<double, 3>> local_velocities;  // Velocities of this rank's particles
  std::vector<std::array<double, 3>> local_forces;      // Forces on this rank's particles

  double minimum_image(double dist);
  double lj_potential(double r2);
  double lj_potential_with_cutoff(double r2);
  double lj_force(double r2);
  double lj_force_with_cutoff(double r2);
};

/*! \brief Initialize a molecular dynamics simulation
 *
 * \param [in]  box_size_in
 *                   Length of each side of the periodic simulation cell, which is cubic.
 * \param [in]  nparticles_in
 *                   Number of particles in the simulation.
 */

MDSimulationMPI::MDSimulationMPI(double box_size_in, int nparticles_global_in, MPI_Comm comm_in)
    : comm(comm_in), box_size(box_size_in), nparticles_global(nparticles_global_in) {

  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);

  cutoff = 2.5;
  cutoff2 = cutoff * cutoff;

  int base_nparticles = nparticles_global / size;
  int remainder = nparticles_global % size;
  
  // get particle count for each rank
  nparticles_local = base_nparticles;
  if (rank < remainder) {
    nparticles_local += 1;
  }

  // get global particle indices for each rank
  global_start_index = rank * base_nparticles + std::min(rank, remainder);

  local_positions.reserve(nparticles_local);
  local_velocities.reserve(nparticles_local);
  local_forces.reserve(nparticles_local);

  // Initialize the particles on a rough grid
  int particles_per_side = std::ceil( std::pow(nparticles_global, 1.0/3.0) );
  double particle_spacing = box_size / (particles_per_side + 1);

  for (int ilocal = 0; ilocal < nparticles_local; ilocal++) {
    int iglobal = global_start_index + ilocal;

    int ix = iglobal % particles_per_side;
    int iy = (iglobal / particles_per_side) % particles_per_side;
    int iz = iglobal / (particles_per_side * particles_per_side);

    local_positions.push_back({
      particle_spacing * ix + ( 0.5 * particle_spacing ),
      particle_spacing * iy + ( 0.5 * particle_spacing ),
      particle_spacing * iz + ( 0.5 * particle_spacing )
    });

    std::mt19937 gen(iglobal);
    std::uniform_real_distribution<double> random_vel(-0.5, 0.5);
    local_velocities.push_back({random_vel(gen), random_vel(gen), random_vel(gen)});

    local_forces.push_back({0.0, 0.0, 0.0});
  }

  lj_potential_at_cutoff = lj_potential(cutoff2);
}


/*! \brief Evaluate the Lennard-Jones potential associated with a specific particle separation.
 *
 * \param [in]  r2
 *                   Square of the distance between two particles.
 */
double MDSimulationMPI::lj_potential(double r2) {
  double inv_r2 = 1.0 / r2;
  double inv_r6 = inv_r2 * inv_r2 * inv_r2;
  return 4.0 * (inv_r6 * inv_r6 - inv_r6);
}

/*! \brief Evaluate the Lennard-Jones potential associated with a specific particle separation, with a cutoff.
 *
 * \param [in]  r2
 *                   Square of the distance between two particles.
 */
double MDSimulationMPI::lj_potential_with_cutoff(double r2) {
  if (r2 < cutoff2) {
    return lj_potential(r2) - lj_potential_at_cutoff;
  }
  else {
    return 0.0;
  }
}

/*! \brief Evaluate the Lennard-Jones force for a specific particle separation.
 *
 * \param [in]  r2
 *                   Square of the distance between two particles.
 */
double MDSimulationMPI::lj_force(double r2) {
  double inv_r2 = 1.0 / r2;
  double inv_r6 = inv_r2 * inv_r2 * inv_r2;
  return 24.0 * inv_r2 * (2.0 * inv_r6 * inv_r6 - inv_r6);
}

/*! \brief Evaluate the Lennard-Jones force for a specific particle separation, with a cutoff.
 *
 * \param [in]  r2
 *                   Square of the distance between two particles.
 */
double MDSimulationMPI::lj_force_with_cutoff(double r2) {
  if (r2 < cutoff2) {
    return lj_force(r2);
  }
  else {
    return 0.0;
  }
}

/*! \brief Account for periodic boundary conditions by returning the smallest magnitude distance between two particles.
 *
 * \param [in]  dist
 *                   Distance between the particles
 */
double MDSimulationMPI::minimum_image(double dist) {
  if (dist > 0.5 * box_size) dist -= box_size;
  if (dist < -0.5 * box_size) dist += box_size;
  return dist;
}

/*! \brief Run a molecular dynamics simulation.
 *
 * \param [in]  nsteps
 *                   Number of time integration steps to perform.
 * \param [in]  dt
 *                   Size of the timestep (reduced Lennard-Jones units).
 * \param [in]  print_per_iteration
 *                   If true, print energies each iteration (default: false).
 * \return Final potential, kinetic, and total energies from the last step.
 */
FinalEnergies MDSimulationMPI::run(int nsteps, double dt, TimingData& timings, bool print_per_iteration) {

  FinalEnergies result = {0.0, 0.0, 0.0};

  // adding variables to look at the strong scaling of these components
  double time_position_update = 0.0;
  double time_local_force = 0.0;
  double time_cross_rank = 0.0;
  double time_kinetic = 0.0;
  double time_velocity_update = 0.0;
  double time_reductions = 0.0;

  // Main simulation loop
  for (int istep = 0; istep < nsteps; ++istep) {

    double t0 = MPI_Wtime();

    // Update the particle positions
    for (int iparticle = 0; iparticle < nparticles_local; ++iparticle) {

      // Update the positions
      local_positions[iparticle][0] += local_velocities[iparticle][0] * dt;
      local_positions[iparticle][1] += local_velocities[iparticle][1] * dt;
      local_positions[iparticle][2] += local_velocities[iparticle][2] * dt;

      // Apply periodic boundary conditions; ensure that particles outside the box wrap to the other side
      for (int idimension = 0; idimension < 3; ++idimension) {
        if (local_positions[iparticle][idimension] < 0.0) local_positions[iparticle][idimension] += box_size;
        if (local_positions[iparticle][idimension] >= box_size) local_positions[iparticle][idimension] -= box_size;
      }
    }

    time_position_update += MPI_Wtime() - t0;

    // Zero the energy and forces
    double local_potential_energy = 0.0;
    double local_kinetic_energy = 0.0;

    for (int iparticle = 0; iparticle < nparticles_local; ++iparticle) {
      local_forces[iparticle] = {0.0, 0.0, 0.0};
    }

  t0 = MPI_Wtime();

  // Evaluate the energy and forces
  for (int iparticle = 0; iparticle < nparticles_local; ++iparticle) {
    for (int jparticle = iparticle + 1; jparticle < nparticles_local; ++jparticle) {

        double dx = minimum_image(local_positions[iparticle][0] - local_positions[jparticle][0]);
        double dy = minimum_image(local_positions[iparticle][1] - local_positions[jparticle][1]);
        double dz = minimum_image(local_positions[iparticle][2] - local_positions[jparticle][2]);
        double r2 = (dx * dx) + (dy * dy) + (dz * dz);

        double f = lj_force_with_cutoff(r2);

        // update forces for particle i
        local_forces[iparticle][0] += f * dx;
        local_forces[iparticle][1] += f * dy;
        local_forces[iparticle][2] += f * dz;

        // update forces for particle j
        local_forces[jparticle][0] -= f * dx;
        local_forces[jparticle][1] -= f * dy;
        local_forces[jparticle][2] -= f * dz;

        local_potential_energy += lj_potential_with_cutoff(r2);
    }
  }

  time_local_force += MPI_Wtime() - t0;

  t0 = MPI_Wtime();

    ///////////////////////////// START CROSS-RANK CALCULATIONS!! //////////////////////////////////////

  // Evaluate the energy and forces across ranks
  for (int irank = 0; irank < size; ++irank) {
    for (int jrank = irank + 1; jrank < size; ++jrank) {

      int partner_rank = -1;

      // determine the partner rank for this rank pair
      if (rank == irank) {
        partner_rank = jrank;
      } else if (rank == jrank) {
        partner_rank = irank;
      }

      if (partner_rank != -1) {
        
        int nparticles_remote = 0;
        // send the number of particles on the remote rank to the local rank
        MPI_Sendrecv(&nparticles_local, 1, MPI_INT, partner_rank, 0,
                    &nparticles_remote, 1, MPI_INT, partner_rank, 0,
                    comm, MPI_STATUS_IGNORE);

        std::vector<std::array<double, 3>> remote_positions(nparticles_remote);
        // send the positions of the particles on the remote rank to the local rank
        MPI_Sendrecv(reinterpret_cast<double*>(local_positions.data()),
                    3 * nparticles_local, MPI_DOUBLE, partner_rank, 1,
                    reinterpret_cast<double*>(remote_positions.data()),
                    3 * nparticles_remote, MPI_DOUBLE, partner_rank, 1,
                    comm, MPI_STATUS_IGNORE);

        std::vector<std::array<double, 3>> remote_force_contrib(
            nparticles_remote, {0.0, 0.0, 0.0});
        std::vector<std::array<double, 3>> incoming_force_contrib(
            nparticles_local, {0.0, 0.0, 0.0});

        // only the lower-ranked side computes this rank-pair interaction
        if (rank == irank) {
          for (int ilocal = 0; ilocal < nparticles_local; ++ilocal) {
            for (int jremote = 0; jremote < nparticles_remote; ++jremote) {
              double dx = minimum_image(local_positions[ilocal][0] - remote_positions[jremote][0]);
              double dy = minimum_image(local_positions[ilocal][1] - remote_positions[jremote][1]);
              double dz = minimum_image(local_positions[ilocal][2] - remote_positions[jremote][2]);
              double r2 = (dx * dx) + (dy * dy) + (dz * dz);

              if (r2 < cutoff2) {
                double f = lj_force_with_cutoff(r2);

                local_forces[ilocal][0] += f * dx;
                local_forces[ilocal][1] += f * dy;
                local_forces[ilocal][2] += f * dz;

                remote_force_contrib[jremote][0] -= f * dx;
                remote_force_contrib[jremote][1] -= f * dy;
                remote_force_contrib[jremote][2] -= f * dz;

                local_potential_energy += lj_potential_with_cutoff(r2);
              }
            }
          }
        }

        // send the force contributions from the remote rank to the local rank
        MPI_Sendrecv(reinterpret_cast<double*>(remote_force_contrib.data()),
                    3 * nparticles_remote, MPI_DOUBLE, partner_rank, 2,
                    reinterpret_cast<double*>(incoming_force_contrib.data()),
                    3 * nparticles_local, MPI_DOUBLE, partner_rank, 2,
                    comm, MPI_STATUS_IGNORE);

        for (int ilocal = 0; ilocal < nparticles_local; ++ilocal) {
          local_forces[ilocal][0] += incoming_force_contrib[ilocal][0];
          local_forces[ilocal][1] += incoming_force_contrib[ilocal][1];
          local_forces[ilocal][2] += incoming_force_contrib[ilocal][2];
        }
      }

      MPI_Barrier(comm);
    }
  }

  time_cross_rank += MPI_Wtime() - t0;

    t0 = MPI_Wtime();

    // Compute the kinetic energy
    for (int ilocal = 0; ilocal < nparticles_local; ++ilocal) {
      local_kinetic_energy += 0.5 * local_velocities[ilocal][0] * local_velocities[ilocal][0];
      local_kinetic_energy += 0.5 * local_velocities[ilocal][1] * local_velocities[ilocal][1];
      local_kinetic_energy += 0.5 * local_velocities[ilocal][2] * local_velocities[ilocal][2];
    }
    
    time_kinetic += MPI_Wtime() - t0;  

    t0 = MPI_Wtime();

    // Update the particle velocities
    for (int ilocal = 0; ilocal < nparticles_local; ++ilocal) {
      local_velocities[ilocal][0] += local_forces[ilocal][0] * dt;
      local_velocities[ilocal][1] += local_forces[ilocal][1] * dt;
      local_velocities[ilocal][2] += local_forces[ilocal][2] * dt;
    }

    time_velocity_update += MPI_Wtime() - t0;
  
    double global_potential_energy = 0.0;
    double global_kinetic_energy = 0.0;

    t0 = MPI_Wtime();

    MPI_Reduce(&local_potential_energy, &global_potential_energy, 1, MPI_DOUBLE, MPI_SUM, 0, comm);
    MPI_Reduce(&local_kinetic_energy, &global_kinetic_energy, 1, MPI_DOUBLE, MPI_SUM, 0, comm);

    time_reductions += MPI_Wtime() - t0;

    double global_total_energy = global_potential_energy + global_kinetic_energy;

    result.potential = global_potential_energy;
    result.kinetic = global_kinetic_energy;
    result.total = global_total_energy;

    // print output (optional and off by default)
    if (print_per_iteration && rank == 0) {
      std::cout << "Iteration " << istep << '\n';
      std::cout << "    Potential Energy: " << global_potential_energy << '\n';
      std::cout << "    Kinetic Energy:   " << global_kinetic_energy << '\n';
      std::cout << "    Total Energy:     " << global_total_energy << "\n\n";
    }
  }
  if (rank == 0) { std::cout << "Simulation completed." << '\n'; }

  timings.position_update = time_position_update;
  timings.local_force = time_local_force;
  timings.cross_rank = time_cross_rank;
  timings.kinetic = time_kinetic;
  timings.velocity_update = time_velocity_update;
  timings.reductions = time_reductions;

  return result;
}

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);

  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  int nparticles = 10000;  // default

  if (argc > 1) {
    nparticles = std::atoi(argv[1]);
  }

  MDSimulationMPI mysimulation(20.0, nparticles, MPI_COMM_WORLD);

  MPI_Barrier(MPI_COMM_WORLD);
  double start_time = MPI_Wtime();

  TimingData timings = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

  FinalEnergies energies = mysimulation.run(100, 0.005, timings);

  MPI_Barrier(MPI_COMM_WORLD);
  double end_time = MPI_Wtime();

  double local_elapsed = end_time - start_time;
  double max_elapsed = 0.0;

  // reduce the elapsed time across all ranks using slowest rank as the reference
  MPI_Reduce(&local_elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

  double max_position_update = 0.0;
  double max_local_force = 0.0;
  double max_cross_rank = 0.0;
  double max_kinetic = 0.0;
  double max_velocity_update = 0.0;
  double max_reductions = 0.0;

  MPI_Reduce(&timings.position_update, &max_position_update, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  MPI_Reduce(&timings.local_force, &max_local_force, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  MPI_Reduce(&timings.cross_rank, &max_cross_rank, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  MPI_Reduce(&timings.kinetic, &max_kinetic, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  MPI_Reduce(&timings.velocity_update, &max_velocity_update, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  MPI_Reduce(&timings.reductions, &max_reductions, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

if (rank == 0) {
  std::cout << "Wall time (s): " << max_elapsed << '\n';
  std::cout << "Position update time (s): " << max_position_update << '\n';
  std::cout << "Local force time (s): " << max_local_force << '\n';
  std::cout << "Cross-rank time (s): " << max_cross_rank << '\n';
  std::cout << "Kinetic energy time (s): " << max_kinetic << '\n';
  std::cout << "Velocity update time (s): " << max_velocity_update << '\n';
  std::cout << "Reduction time (s): " << max_reductions << '\n';
  std::cout << "Potential Energy: " << energies.potential << '\n';
  std::cout << "Kinetic Energy:   " << energies.kinetic << '\n';
  std::cout << "Total Energy:     " << energies.total << '\n';
}

  MPI_Finalize();
  return 0;
}
