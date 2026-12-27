// Included by core.cuh inside namespace warp. Indexed by Type.
// armor = flak, medium, heavy, wood, concrete; warhead = AP, SA, ApocAP, HARVWH.
HD constexpr Stat stat(int type) {
    switch(type) {
        case HARV: return {1000,1400,881,10,1408,30,20,1,3};
        case HTNK: return {400,900,735,15,1472,90,65,2,0};
        case E2: return {125,100,62,10,1024,15,25,0,1};
        case MTNK: return {300,700,660,17,1280,65,60,2,0};
        case LTNK: return {300,700,660,17,1280,65,60,2,0};
        case APOC: return {800,1750,1102,10,1472,100,80,2,2};
        case NAREFN: case NAWEAP: return {1000,2000,1259,0,0,0,0,3,0};
        case NACNST: return {1000,3000,1889,0,0,0,0,4,0};
        default: return {};
    }
}
HD constexpr int versus(int wh,int armor) {
    switch(wh) {
        case 0: return armor==0 ? 25 : armor==3 ? 65 : armor==4 ? 60 : 100;
        case 1: return armor==0 ? 80 : armor==3 ? 75 : 25;
        case 2: return armor==0 ? 25 : armor==4 ? 70 : 100;
        case 3: return armor==0 ? 80 : armor==4 ? 10 : 20;
        default: return 0;
    }
}
