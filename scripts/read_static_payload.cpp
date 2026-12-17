// Read-only static measurements. No motion, configuration, or recovery calls.
#include <franka/model.h>
#include <franka/robot.h>
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <cmath>
#include <stdexcept>
template<class T> void emit(const T& a){for(double v:a) std::cout<<' '<<v;}
int main(int argc,char**argv) try {
  if(argc!=2) throw std::runtime_error("expected robot IP");
  franka::Robot robot(argv[1],franka::RealtimeConfig::kIgnore);
  auto model=robot.loadModel();
  auto first=robot.readOnce();
  std::cout<<std::setprecision(15);
  auto nonzero=[](double v){return v!=0;};
  for(int i=0;i<1500;i++){
    auto s=robot.readOnce();
    if(s.robot_mode!=franka::RobotMode::kIdle || s.current_errors ||
       std::any_of(s.joint_contact.begin(),s.joint_contact.end(),nonzero) ||
       std::any_of(s.cartesian_contact.begin(),s.cartesian_contact.end(),nonzero) ||
       std::any_of(s.joint_collision.begin(),s.joint_collision.end(),nonzero) ||
       std::any_of(s.cartesian_collision.begin(),s.cartesian_collision.end(),nonzero))
      throw std::runtime_error("not idle or error/contact/collision flag");
    for(int j=0;j<7;j++)
      if(std::abs(s.dq[j])>.02 || std::abs(s.q[j]-first.q[j])>.0005)
        throw std::runtime_error("not stationary");
    auto g=[&](double m,std::array<double,3> c){
      return model.gravity(s.q,m,c,s.O_ddP_O);
    };
    auto base=g(.5,{}),unit=g(1,{});
    for(int j=0;j<7;j++)base[j]=2*base[j]-unit[j];
    std::cout<<s.time.toMSec();emit(s.q);emit(s.dq);emit(s.tau_J);emit(base);
    for(int j=0;j<7;j++)std::cout<<' '<<unit[j]-base[j];
    for(int k=0;k<3;k++){
      std::array<double,3> c{};c[k]=.1;
      auto shifted=g(1,c);
      for(int j=0;j<7;j++)std::cout<<' '<<(shifted[j]-unit[j])*10;
    }
    emit(model.pose(franka::Frame::kFlange,s));emit(s.O_ddP_O);
    std::cout<<' '<<s.m_total;emit(s.F_x_Ctotal);emit(s.O_F_ext_hat_K);
    emit(g(s.m_total,s.F_x_Ctotal));std::cout<<'\n';
  }
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
